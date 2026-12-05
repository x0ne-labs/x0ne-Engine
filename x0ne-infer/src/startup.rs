//! The start-up timeline: one line in the journal per stage of a start, so a
//! cold start can be read stage by stage instead of deduced from the client's
//! clock.
//!
//! A line names its stage and three times: what the stage took (the time
//! since the line before), the monotonic time since the process began, and
//! `CLOCK_BOOTTIME`, which places the process in the machine's boot (kernel,
//! initrd, the units before this one).
//!
//! SECURITY: a line holds a stage name of the closed list below and numbers
//! read from two clocks (or the words `boot clock unreadable` in place of
//! the third), nothing else: no model name, no digest, no address, no key,
//! nothing of a request. The times themselves are what a host sees already
//! (the machine's creation, its connections, its GPU's activity).
//!
//! A stage has one line, the first time it is marked. A line whose write
//! fails is lost, and the timeline adds no panic. A stderr that blocks still
//! blocks the stage that writes to it.
//!
//! To read them: the production image does not print its journal on the
//! serial console (x0ne-OS, `boot-report`), so a measurement needs a test
//! image that copies the lines out.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The stages of a start, in the order a cloud start goes through them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// `main` entered: its boot time is when the image handed over.
    Process,
    /// The TD's own evidence collected and judged (quote, GPU, Intel PCS).
    Attestation,
    /// Every file of the model in the store, downloaded or found there:
    /// about nothing when another unit downloaded them before this process
    /// (`x0ne-infer fetch`). An installed copy that fails its check is
    /// downloaded again after this line, inside `hashing`.
    /// Sealed weights are checked as they come, so their hashing is not in
    /// `hashing`: fetched from the config's source, it is in this line; given
    /// by `--sealed-weights`, the file is read and checked before the
    /// evidence is collected, in `attestation`.
    WeightPull,
    /// The weights hashed against the catalog, the served digest pinned.
    Hashing,
    /// The backend opened and the TLS port bound: a client can now ask for
    /// the attestation document.
    Listening,
    /// The session key released by the client, after its own verdict.
    Key,
    /// The model loaded onto its device.
    ModelLoad,
    /// One generation before any question.
    WarmUp,
    /// Serving.
    Ready,
}

impl Stage {
    /// Every stage, in order.
    pub const ORDER: [Stage; 9] = [
        Stage::Process,
        Stage::Attestation,
        Stage::WeightPull,
        Stage::Hashing,
        Stage::Listening,
        Stage::Key,
        Stage::ModelLoad,
        Stage::WarmUp,
        Stage::Ready,
    ];

    /// The stage's name in its line.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Process => "process",
            Stage::Attestation => "attestation",
            Stage::WeightPull => "weight pull",
            Stage::Hashing => "hashing",
            Stage::Listening => "listening",
            Stage::Key => "key",
            Stage::ModelLoad => "model load",
            Stage::WarmUp => "warm-up",
            Stage::Ready => "ready",
        }
    }
}

/// The two clocks at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    /// Monotonic time since the timeline was made, at the top of `main`.
    pub process: Duration,
    /// `CLOCK_BOOTTIME`; `None` when the kernel refused the reading.
    pub boot: Option<Duration>,
}

/// A stage's line, without the journal's `x0ne-infer: ` prefix. `took` is the
/// time since the line before.
pub fn line(stage: Stage, took: Duration, at: Reading) -> String {
    match at.boot {
        Some(boot) => format!(
            "start-up: {} +{:.3} s ({:.3} s since the process began, {:.3} s since boot)",
            stage.name(),
            took.as_secs_f64(),
            at.process.as_secs_f64(),
            boot.as_secs_f64(),
        ),
        None => format!(
            "start-up: {} +{:.3} s ({:.3} s since the process began, boot clock unreadable)",
            stage.name(),
            took.as_secs_f64(),
            at.process.as_secs_f64(),
        ),
    }
}

/// `CLOCK_BOOTTIME`: the time since the kernel booted, suspend included.
pub fn boottime() -> Option<Duration> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a timespec of this frame, written by the kernel.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut t) };
    if rc != 0 {
        return None;
    }
    Some(Duration::new(
        u64::try_from(t.tv_sec).ok()?,
        u32::try_from(t.tv_nsec).ok()?,
    ))
}

type Clock = Box<dyn Fn() -> Reading + Send + Sync>;
/// Writes one stage's line; an error is a journal that took nothing.
type Sink = Box<dyn Fn(Stage, Duration, Reading) -> std::io::Result<()> + Send + Sync>;

/// One start's timeline: [`Timeline::mark`] writes a stage's line.
pub struct Timeline {
    clock: Clock,
    sink: Sink,
    /// The process time of the line before, and the stages marked so far.
    last: Mutex<(Duration, Vec<Stage>)>,
}

impl Timeline {
    /// The process's own: made at the top of `main`, lines on stderr, the
    /// journal, as every other line of `x0ne-infer`. The formats are
    /// [`line()`]'s, written here so that the list of the served code's writers
    /// holds them. `writeln!` and not `eprintln!`, which panics when stderr
    /// refuses the write: the key's handler marks its stage after it took the
    /// key, and the load's task marks three, so a panic there would leave the
    /// TD answering 409 to every key or loading for ever.
    pub fn system() -> Self {
        let began = Instant::now();
        Self::with(
            Box::new(move || Reading {
                process: began.elapsed(),
                boot: boottime(),
            }),
            Box::new(|stage, took, at| {
                use std::io::Write;
                let _ = match at.boot {
                    Some(boot) => writeln!(
                        std::io::stderr(),
                        "x0ne-infer: start-up: {} +{:.3} s ({:.3} s since the process began, {:.3} s since boot)",
                        stage.name(),
                        took.as_secs_f64(),
                        at.process.as_secs_f64(),
                        boot.as_secs_f64(),
                    ),
                    None => writeln!(
                        std::io::stderr(),
                        "x0ne-infer: start-up: {} +{:.3} s ({:.3} s since the process began, boot clock unreadable)",
                        stage.name(),
                        took.as_secs_f64(),
                        at.process.as_secs_f64(),
                    ),
                };
                Ok(())
            }),
        )
    }

    /// Reads no clock and writes nothing: tests that look at something else.
    pub fn quiet() -> Self {
        Self::with(
            Box::new(|| Reading {
                process: Duration::ZERO,
                boot: None,
            }),
            Box::new(|_, _, _| Ok(())),
        )
    }

    /// On a clock and a sink of the caller's.
    pub fn with(clock: Clock, sink: Sink) -> Self {
        Self {
            clock,
            sink,
            last: Mutex::new((Duration::ZERO, Vec::new())),
        }
    }

    /// `stage` ended now: its line is written, once. A stage marked again
    /// writes nothing and moves no time; a line the sink refuses is lost,
    /// and the start goes on.
    pub fn mark(&self, stage: Stage) {
        let at = (self.clock)();
        let took = {
            let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
            if last.1.contains(&stage) {
                return;
            }
            last.1.push(stage);
            let took = at.process.saturating_sub(last.0);
            last.0 = at.process;
            took
        };
        let _ = (self.sink)(stage, took, at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// A timeline on a clock the test moves, its lines kept.
    fn scripted(
        boot_at_start: Option<Duration>,
    ) -> (Timeline, Arc<Mutex<Duration>>, Arc<Mutex<Vec<String>>>) {
        let now = Arc::new(Mutex::new(Duration::ZERO));
        let lines = Arc::new(Mutex::new(Vec::new()));
        let (clock_now, kept) = (now.clone(), lines.clone());
        let timeline = Timeline::with(
            Box::new(move || {
                let process = *clock_now.lock().unwrap();
                Reading {
                    process,
                    boot: boot_at_start.map(|b| b + process),
                }
            }),
            Box::new(move |stage, took, at| {
                kept.lock().unwrap().push(line(stage, took, at));
                Ok(())
            }),
        );
        (timeline, now, lines)
    }

    /// The lines of a whole start, word for word: what a reader of the
    /// journal greps, and what the measurement scripts parse.
    #[test]
    fn a_start_writes_one_line_per_stage_with_both_clocks() {
        let (timeline, now, lines) = scripted(Some(Duration::from_millis(21_730)));
        let ends_ms = [
            0u64, 3_412, 28_512, 34_512, 34_812, 37_700, 45_700, 46_200, 46_201,
        ];
        for (stage, end) in Stage::ORDER.iter().zip(ends_ms) {
            *now.lock().unwrap() = Duration::from_millis(end);
            timeline.mark(*stage);
        }
        assert_eq!(
            *lines.lock().unwrap(),
            [
                "start-up: process +0.000 s (0.000 s since the process began, 21.730 s since boot)",
                "start-up: attestation +3.412 s (3.412 s since the process began, 25.142 s since boot)",
                "start-up: weight pull +25.100 s (28.512 s since the process began, 50.242 s since boot)",
                "start-up: hashing +6.000 s (34.512 s since the process began, 56.242 s since boot)",
                "start-up: listening +0.300 s (34.812 s since the process began, 56.542 s since boot)",
                "start-up: key +2.888 s (37.700 s since the process began, 59.430 s since boot)",
                "start-up: model load +8.000 s (45.700 s since the process began, 67.430 s since boot)",
                "start-up: warm-up +0.500 s (46.200 s since the process began, 67.930 s since boot)",
                "start-up: ready +0.001 s (46.201 s since the process began, 67.931 s since boot)",
            ]
        );
    }

    /// The stages a cloud start goes through, in its order: a stage added or
    /// moved changes what the journal's readers parse.
    #[test]
    fn the_stages_and_their_order_are_pinned() {
        let names: Vec<_> = Stage::ORDER.iter().map(|s| s.name()).collect();
        assert_eq!(
            names,
            [
                "process",
                "attestation",
                "weight pull",
                "hashing",
                "listening",
                "key",
                "model load",
                "warm-up",
                "ready"
            ]
        );
    }

    /// A kernel that refuses `CLOCK_BOOTTIME` costs the boot time, not the line.
    #[test]
    fn a_line_without_the_boot_clock_says_so() {
        let (timeline, now, lines) = scripted(None);
        *now.lock().unwrap() = Duration::from_millis(1_250);
        timeline.mark(Stage::Attestation);
        assert_eq!(
            *lines.lock().unwrap(),
            ["start-up: attestation +1.250 s (1.250 s since the process began, boot clock unreadable)"]
        );
    }

    /// SECURITY: the journal may be read by the host. A line is its stage's
    /// name and three times, whatever the stage: nothing a caller could pass
    /// reaches it, since `mark` takes a stage of the closed list and no text.
    #[test]
    fn a_line_holds_a_stage_name_and_times_only() {
        for stage in Stage::ORDER {
            let l = line(
                stage,
                Duration::from_millis(1_001),
                Reading {
                    process: Duration::from_millis(2_002),
                    boot: Some(Duration::from_millis(3_003)),
                },
            );
            let rest = l
                .strip_prefix("start-up: ")
                .and_then(|r| r.strip_prefix(stage.name()))
                .unwrap_or_else(|| panic!("{l}"));
            assert_eq!(
                rest, " +1.001 s (2.002 s since the process began, 3.003 s since boot)",
                "{l}"
            );
            assert!(
                stage
                    .name()
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b == b' ' || b == b'-'),
                "{}",
                stage.name()
            );
        }
    }

    /// The process's timeline reads the kernel's two clocks: the boot clock is
    /// ahead of the process's own, and neither goes back.
    #[test]
    fn the_system_clocks_are_read_and_move_forward() {
        let a = boottime().expect("CLOCK_BOOTTIME on this kernel");
        let b = boottime().expect("CLOCK_BOOTTIME on this kernel");
        assert!(a > Duration::ZERO && b >= a, "{a:?} {b:?}");
        let timeline = Timeline::system();
        let first = (timeline.clock)();
        let second = (timeline.clock)();
        assert!(second.process >= first.process);
        assert!(first.boot.expect("boot clock") >= first.process);
    }

    /// A write that fails (a pipe whose reader is gone, a full disk) costs
    /// the line and nothing else: `mark` returns, and the next line
    /// counts from this stage's end all the same. `eprintln!` panicked there,
    /// in the key's handler after the key was taken and in the load's task.
    #[test]
    fn a_line_the_journal_refuses_is_lost_and_nothing_else() {
        let now = Arc::new(Mutex::new(Duration::ZERO));
        let asked = Arc::new(Mutex::new(Vec::new()));
        let (clock_now, kept) = (now.clone(), asked.clone());
        let timeline = Timeline::with(
            Box::new(move || Reading {
                process: *clock_now.lock().unwrap(),
                boot: None,
            }),
            Box::new(move |stage, took, _| {
                kept.lock().unwrap().push((stage, took));
                Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
            }),
        );
        *now.lock().unwrap() = Duration::from_millis(400);
        timeline.mark(Stage::Key);
        *now.lock().unwrap() = Duration::from_millis(1_000);
        timeline.mark(Stage::ModelLoad);
        assert_eq!(
            *asked.lock().unwrap(),
            [
                (Stage::Key, Duration::from_millis(400)),
                (Stage::ModelLoad, Duration::from_millis(600)),
            ]
        );
    }

    /// A stage has one line. An installed copy that fails its check and is
    /// replaced makes the intake say "the files are there" twice: the first
    /// word is the line, and the second writes nothing and moves no time.
    #[test]
    fn a_stage_marked_again_writes_nothing() {
        let (timeline, now, lines) = scripted(None);
        *now.lock().unwrap() = Duration::from_millis(100);
        timeline.mark(Stage::WeightPull);
        *now.lock().unwrap() = Duration::from_millis(2_100);
        timeline.mark(Stage::WeightPull);
        *now.lock().unwrap() = Duration::from_millis(3_100);
        timeline.mark(Stage::Hashing);
        assert_eq!(
            *lines.lock().unwrap(),
            [
                "start-up: weight pull +0.100 s (0.100 s since the process began, boot clock unreadable)",
                "start-up: hashing +3.000 s (3.100 s since the process began, boot clock unreadable)",
            ]
        );
    }

    /// The process's own sink prints the format itself, so the list of the
    /// served code's writers (`tests/served_writers.rs`) holds the format and
    /// not a `{line}`. Its two formats are [`line`]'s behind the journal's
    /// prefix, and it drops the write's error instead of panicking on it.
    #[test]
    fn the_journal_is_written_in_the_lines_own_formats_and_never_panics() {
        let source = include_str!("startup.rs");
        let code = &source[..source.find("#[cfg(test)]").expect("the tests")];
        let system = &code[code.find("pub fn system()").expect("system")..];
        let system = &system[..system.find("\n    }\n").expect("its end")];
        let system = system.split_whitespace().collect::<Vec<_>>().join(" ");
        let of_line = &code[code.find("pub fn line(").expect("line")..];
        let of_line = &of_line[..of_line.find("\n}\n").expect("its end")];
        for format in [
            "start-up: {} +{:.3} s ({:.3} s since the process began, {:.3} s since boot)",
            "start-up: {} +{:.3} s ({:.3} s since the process began, boot clock unreadable)",
        ] {
            assert_eq!(
                of_line.matches(&format!("\"{format}\"")).count(),
                1,
                "{format}"
            );
            let written = format!("writeln!( std::io::stderr(), \"x0ne-infer: {format}\",");
            assert_eq!(system.matches(&written).count(), 1, "{format}");
        }
        assert!(system.contains("let _ = match at.boot {"), "{system}");
        for panics in ["eprintln!", "eprint!", "unwrap", "expect"] {
            assert!(!system.contains(panics), "{panics}");
        }
    }
}
