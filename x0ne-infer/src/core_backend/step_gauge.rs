//! make bench's gauge of the blind batch's steps, in test builds only: the lib
//! test binary that `make bench` runs is the one build that has it. With
//! `X0NE_BENCH_STEP_TIMES` set, `bench_tests::gpu::load` serves a batch whose engine is
//! [`Timed`]: on the host, how long each step's preparation and launch took, by kind, and when
//! each launch was called. After each level it prints [`report`] on its stderr, with the
//! boundaries the step thread counted as passed
//! ([`crate::core_batch::CoreBatchModel::overruns`]). Nothing of it reaches a client: not an
//! answer, a header, nor a served metric.
//!
//! A launch is timed from its call to its return: Core's input block copied in, the step's
//! graph, the output box copied out and waited for, then Core's zeroing of its transient
//! buffers and its bookkeeping of the slots (`x0ne_core_runtime::batch::BatchEngine::launch`).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{json, Value};

use crate::core_batch::{BatchShape, BatchStep, LaunchIn, StepIn, StepKind, StepOut, Windows};

/// One launch: the kind of its step, its index, when it was called, how long until it
/// returned.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Launch {
    pub kind: StepKind,
    pub index: u64,
    pub at: Instant,
    pub took: Duration,
}

/// What the gauge saw since it was last taken.
#[derive(Debug, Default)]
pub(crate) struct Taken {
    /// Where the step thread's grid starts, as near as [`Timed::new`] sees it: just before
    /// [`crate::core_batch::CoreBatchModel::over`] reads the clock for its origin.
    pub origin: Option<Instant>,
    pub launches: Vec<Launch>,
    /// Each preparation: the kind of the step it prepared, and how long it took.
    pub prepares: Vec<(StepKind, Duration)>,
}

/// What [`Timed`] records, until it is taken.
#[derive(Debug, Default)]
pub(crate) struct Gauge(Mutex<Taken>);

impl Gauge {
    fn with<R>(&self, f: impl FnOnce(&mut Taken) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn launched(&self, launch: Launch) {
        self.with(|t| t.launches.push(launch));
    }

    fn prepared(&self, kind: StepKind, took: Duration) {
        self.with(|t| t.prepares.push((kind, took)));
    }

    /// What was recorded since the last take, which it empties; the origin stays.
    pub(crate) fn take(&self) -> Taken {
        self.with(|t| Taken {
            origin: t.origin,
            launches: std::mem::take(&mut t.launches),
            prepares: std::mem::take(&mut t.prepares),
        })
    }
}

/// An engine that steps a batch, each preparation and launch of its timed into a [`Gauge`].
pub(crate) struct Timed<B> {
    inner: B,
    gauge: Arc<Gauge>,
}

impl<B: BatchStep> Timed<B> {
    /// `inner`, timed into `gauge`, whose origin is now: made just before the step thread's
    /// grid starts.
    pub(crate) fn new(inner: B, gauge: Arc<Gauge>) -> Self {
        gauge.with(|t| t.origin = Some(Instant::now()));
        Self { inner, gauge }
    }
}

impl<B: BatchStep> BatchStep for Timed<B> {
    fn shape(&self) -> BatchShape {
        self.inner.shape()
    }
    fn next_kind(&self) -> StepKind {
        self.inner.next_kind()
    }
    fn prepare(&mut self, input: &StepIn<'_>) -> anyhow::Result<()> {
        let kind = self.inner.next_kind();
        let called = Instant::now();
        let prepared = self.inner.prepare(input);
        self.gauge.prepared(kind, called.elapsed());
        prepared
    }
    fn launch(&mut self, at: LaunchIn) -> anyhow::Result<StepOut<'_>> {
        let called = Instant::now();
        let out = self.inner.launch(at)?;
        let took = called.elapsed();
        self.gauge.launched(Launch {
            kind: out.kind,
            index: out.index,
            at: called,
            took,
        });
        Ok(out)
    }
    fn slot_free(&self, slot: usize) -> bool {
        self.inner.slot_free(slot)
    }
    fn scrub_all(&mut self) -> anyhow::Result<()> {
        self.inner.scrub_all()
    }
}

/// x0ne Core's blind batch of `shape`, as a cloud config that names it loads it (the checks of
/// [`super::open_engine`], then [`super::linked::load_batch`]), its engine [`Timed`] into
/// `gauge`, and the model as itself: the bench reads its overruns.
#[cfg(feature = "cuda")]
pub(crate) fn batch(
    artifacts: &crate::model_spec::ModelArtifacts,
    weights: &crate::backend::WeightFiles<'_>,
    shape: BatchShape,
    windows: Windows,
    gauge: Arc<Gauge>,
) -> anyhow::Result<crate::core_batch::CoreBatchModel> {
    super::check_device("cuda")?;
    super::core_config(&artifacts.config_json)?;
    shape.check()?;
    super::linked::load_batch(artifacts, weights, "cuda", shape, windows, |step| {
        Box::new(Timed::new(step, gauge))
    })
}

/// Microseconds, whole.
fn us(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

/// The wall clock at `at`, nanoseconds since the epoch: the clock now, less the time since
/// `at`. For lining launches up with a trace of the device's (CUPTI), within microseconds.
fn unix_ns(at: Instant) -> Option<u64> {
    let since = at.elapsed();
    let then = SystemTime::now().checked_sub(since)?;
    let ns = then.duration_since(SystemTime::UNIX_EPOCH).ok()?.as_nanos();
    u64::try_from(ns).ok()
}

/// The smallest value with at least `p` per cent of `sorted` at or below it (nearest rank).
fn rank(sorted: &[u64], p: usize) -> u64 {
    let i = (p * sorted.len()).div_ceil(100).max(1) - 1;
    sorted[i.min(sorted.len() - 1)]
}

/// n, min, p50, p99, max and mean of `values`.
fn spread(mut values: Vec<u64>) -> Value {
    if values.is_empty() {
        return json!({"n": 0});
    }
    values.sort_unstable();
    let n = values.len();
    let sum: u64 = values.iter().fold(0, |a, &v| a.saturating_add(v));
    json!({
        "n": n, "min": values[0], "p50": rank(&values, 50), "p99": rank(&values, 99),
        "max": values[n - 1], "mean": sum / u64::try_from(n).unwrap_or(u64::MAX),
    })
}

/// Each launch put on the boundary of the grid (`origin`, decode windows of `windows`)
/// nearest it: how long after it the launch was called (µs, negative before it), and the
/// boundaries passed with no step: between two launches, those past the ones the first one's
/// kind takes. A launch called half a decode window or more after its boundary would be put on
/// the next: the lateness says whether that held.
fn on_grid(origin: Instant, windows: Windows, launches: &[Launch]) -> (Vec<i64>, u64) {
    let w = windows.decode().as_nanos().max(1);
    let mut late = Vec::with_capacity(launches.len());
    let mut skipped = 0u64;
    let mut last: Option<(u128, StepKind)> = None;
    for l in launches {
        let since = l.at.saturating_duration_since(origin).as_nanos();
        let k = (since + w / 2) / w;
        let off = i128::try_from(since).unwrap_or(i128::MAX) - i128::try_from(k * w).unwrap_or(0);
        late.push(i64::try_from(off / 1000).unwrap_or(i64::MAX));
        if let Some((j, kind)) = last {
            let spans = match kind {
                StepKind::Decode => 1,
                StepKind::Prefill => u128::from(windows.prefill_spans()),
            };
            let gap = k.saturating_sub(j).saturating_sub(spans);
            skipped += u64::try_from(gap).unwrap_or(u64::MAX);
        }
        last = Some((k, l.kind));
    }
    (late, skipped)
}

/// Launches per raw line.
const RAW_PART: usize = 256;

/// The lines a level of `clients` prints of what was `taken` during it: one
/// `x0ne-bench-steps: <JSON>`, the summary, with `overruns` (the step thread's count over the
/// level); then `x0ne-bench-steps-raw: <JSON>` lines, every launch in order as
/// `[kind (0 decode, 1 prefill), µs from the origin, µs it took]`.
pub(crate) fn report(
    clients: usize,
    taken: &Taken,
    windows: Windows,
    overruns: u64,
) -> Vec<String> {
    let kind_name = |k: StepKind| match k {
        StepKind::Decode => "decode",
        StepKind::Prefill => "prefill",
    };
    let mut kinds = serde_json::Map::new();
    for kind in [StepKind::Decode, StepKind::Prefill] {
        let launch = taken
            .launches
            .iter()
            .filter(|l| l.kind == kind)
            .map(|l| us(l.took))
            .collect();
        let prepare = taken
            .prepares
            .iter()
            .filter(|(k, _)| *k == kind)
            .map(|&(_, d)| us(d))
            .collect();
        kinds.insert(
            kind_name(kind).into(),
            json!({"launch_us": spread(launch), "prepare_us": spread(prepare)}),
        );
    }
    let origin = taken.origin;
    let (late, skipped) = origin.map_or((Vec::new(), 0), |o| on_grid(o, windows, &taken.launches));
    let (late_min, late_max) = (late.iter().min().copied(), late.iter().max().copied());
    let mut late_abs: Vec<u64> = late.iter().map(|v| v.unsigned_abs()).collect();
    late_abs.sort_unstable();
    let (first, last) = (taken.launches.first(), taken.launches.last());
    let span = match (first, last) {
        (Some(a), Some(b)) => b.at.saturating_duration_since(a.at).as_secs_f64(),
        _ => 0.0,
    };
    let summary = json!({
        "clients": clients, "window_us": us(windows.decode()),
        "prefill_window_us": us(windows.prefill()), "seconds": span,
        "steps": taken.launches.len(), "overruns": overruns,
        "index_first": first.map(|l| l.index), "index_last": last.map(|l| l.index),
        "unix_ns_first": first.and_then(|l| unix_ns(l.at)),
        "unix_ns_last": last.and_then(|l| unix_ns(l.at)),
        "skipped_seen": skipped,
        "late_us": {"min": late_min, "p50": (!late_abs.is_empty()).then(|| rank(&late_abs, 50)),
                    "p99": (!late_abs.is_empty()).then(|| rank(&late_abs, 99)), "max": late_max},
        "kinds": kinds,
    });
    let mut lines = vec![format!("x0ne-bench-steps: {summary}")];
    let parts = taken.launches.len().div_ceil(RAW_PART);
    for (i, part) in taken.launches.chunks(RAW_PART).enumerate() {
        let rows: Vec<Value> = part
            .iter()
            .map(|l| {
                let from = origin.map_or(0, |o| us(l.at.saturating_duration_since(o)));
                json!([u8::from(l.kind == StepKind::Prefill), from, us(l.took)])
            })
            .collect();
        lines.push(format!(
            "x0ne-bench-steps-raw: {}",
            json!({"clients": clients, "part": i, "parts": parts, "launches": rows})
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_batch::SlotOp;

    /// A stand-in engine: its kind by its index (a prefill every `cadence`), each launch
    /// sleeping `launch` and each preparation `prepare`.
    struct Sleepy {
        index: u64,
        cadence: u64,
        prepare: Duration,
        launch: Duration,
        words: Vec<u32>,
        rows: Vec<f32>,
    }

    impl BatchStep for Sleepy {
        fn shape(&self) -> BatchShape {
            BatchShape {
                slots: 1,
                class: 4,
                chunk: 2,
                cadence: 2,
                host_rows: 1,
            }
        }
        fn next_kind(&self) -> StepKind {
            if self.index.is_multiple_of(self.cadence) {
                StepKind::Prefill
            } else {
                StepKind::Decode
            }
        }
        fn prepare(&mut self, _: &StepIn<'_>) -> anyhow::Result<()> {
            std::thread::sleep(self.prepare);
            Ok(())
        }
        fn launch(&mut self, _: LaunchIn) -> anyhow::Result<StepOut<'_>> {
            let kind = self.next_kind();
            std::thread::sleep(self.launch);
            self.index += 1;
            Ok(StepOut {
                kind,
                index: self.index - 1,
                words: &self.words,
                rows: &self.rows,
            })
        }
        fn slot_free(&self, _: usize) -> bool {
            true
        }
        fn scrub_all(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    /// Nearest rank: p50 of 1..=4 is 2, p99 is 4; of one value, that value.
    #[test]
    fn ranks_are_nearest() {
        assert_eq!(rank(&[1, 2, 3, 4], 50), 2);
        assert_eq!(rank(&[1, 2, 3, 4], 99), 4);
        assert_eq!(rank(&[7], 50), 7);
        let v: Vec<u64> = (1..=200).collect();
        assert_eq!((rank(&v, 50), rank(&v, 99)), (100, 198));
        assert_eq!(spread(Vec::new()), json!({"n": 0}));
        assert_eq!(
            spread(vec![4, 1, 3, 2]),
            json!({"n": 4, "min": 1, "p50": 2, "p99": 4, "max": 4, "mean": 2})
        );
    }

    /// Launches on boundaries 1, 2 and 5 of a 10 ms grid, 30 µs late: three steps, two
    /// boundaries passed with none, each launch 30 µs after its boundary. With a prefill window
    /// of two decode windows, a prefill launch on 1 then decodes on 3, 4 and 6: one passed.
    #[test]
    fn the_grid_seen_from_the_launches() {
        let origin = Instant::now();
        let window = Duration::from_millis(10);
        let at = |k: u32| origin + window * k + Duration::from_micros(30);
        let launch = |(kind, k): (StepKind, u32)| Launch {
            kind,
            index: u64::from(k),
            at: at(k),
            took: Duration::from_millis(3),
        };
        let decodes: Vec<Launch> = [1, 2, 5]
            .into_iter()
            .map(|k| launch((StepKind::Decode, k)))
            .collect();
        let (late, skipped) = on_grid(origin, Windows::same(window), &decodes);
        assert_eq!((late, skipped), (vec![30, 30, 30], 2));
        let (p, d) = (StepKind::Prefill, StepKind::Decode);
        let mixed: Vec<Launch> = [(p, 1), (d, 3), (d, 4), (d, 6)]
            .into_iter()
            .map(launch)
            .collect();
        let windows = Windows::by_kind(window, window * 2).unwrap();
        assert_eq!(on_grid(origin, windows, &mixed), (vec![30; 4], 1));
    }

    /// Timed hands each call to its engine, records each preparation and launch by kind, and a
    /// take empties what it recorded; the report counts them by kind and parts the raw lines.
    #[test]
    fn timed_records_each_step_by_kind() {
        let gauge = Arc::new(Gauge::default());
        let mut timed = Timed::new(
            Sleepy {
                index: 0,
                cadence: 2,
                prepare: Duration::from_millis(1),
                launch: Duration::from_millis(2),
                words: vec![7],
                rows: vec![0.5; 3],
            },
            Arc::clone(&gauge),
        );
        let ops = [SlotOp::Idle];
        let input = StepIn {
            ops: &ops,
            chunk: None,
            tokens: 0,
            empties: 0,
            releases: 0,
        };
        for _ in 0..5 {
            timed.prepare(&input).unwrap();
            let out = timed.launch(LaunchIn { on: 0 }).unwrap();
            assert_eq!((out.words, out.rows.len()), (&[7][..], 3));
        }
        let taken = gauge.take();
        assert!(taken.origin.is_some());
        let kinds: Vec<StepKind> = taken.launches.iter().map(|l| l.kind).collect();
        assert_eq!(
            kinds,
            [
                StepKind::Prefill,
                StepKind::Decode,
                StepKind::Prefill,
                StepKind::Decode,
                StepKind::Prefill
            ]
        );
        let prepared: Vec<StepKind> = taken.prepares.iter().map(|p| p.0).collect();
        assert_eq!(prepared, kinds, "a preparation is of the step it prepares");
        assert!(taken
            .launches
            .iter()
            .all(|l| l.took >= Duration::from_millis(2)));
        assert!(taken
            .prepares
            .iter()
            .all(|p| p.1 >= Duration::from_millis(1)));
        let again = gauge.take();
        assert!(again.launches.is_empty() && again.prepares.is_empty());
        assert_eq!(again.origin, taken.origin);

        let windows =
            Windows::by_kind(Duration::from_millis(16), Duration::from_millis(32)).unwrap();
        let lines = report(16, &taken, windows, 3);
        assert_eq!(lines.len(), 2, "{lines:?}");
        let summary: Value =
            serde_json::from_str(lines[0].strip_prefix("x0ne-bench-steps: ").unwrap()).unwrap();
        assert_eq!(summary["clients"], 16);
        assert_eq!(summary["overruns"], 3);
        assert_eq!(summary["steps"], 5);
        assert_eq!(
            (
                summary["index_first"].clone(),
                summary["index_last"].clone()
            ),
            (json!(0), json!(4))
        );
        let (from, to) = (
            summary["unix_ns_first"].as_u64(),
            summary["unix_ns_last"].as_u64(),
        );
        assert!(
            from.is_some_and(|f| to.is_some_and(|t| t >= f)),
            "{from:?} {to:?}"
        );
        assert_eq!(summary["window_us"], 16_000);
        assert_eq!(summary["prefill_window_us"], 32_000);
        assert_eq!(summary["kinds"]["prefill"]["launch_us"]["n"], 3);
        assert_eq!(summary["kinds"]["decode"]["launch_us"]["n"], 2);
        assert_eq!(summary["kinds"]["decode"]["prepare_us"]["n"], 2);
        let raw: Value =
            serde_json::from_str(lines[1].strip_prefix("x0ne-bench-steps-raw: ").unwrap()).unwrap();
        assert_eq!(
            (raw["part"].clone(), raw["parts"].clone()),
            (json!(0), json!(1))
        );
        let rows = raw["launches"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0][0], 1, "the first step prefills");
        assert_eq!(rows[1][0], 0);
    }
}
