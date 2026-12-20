//! The key-release lease as the server enforces it: on the wall clock AND a
//! monotonic one, re-checked when a computation starts, not before its wait,
//! at every step of the computation, and once it is done. A wall clock moved
//! back by the host extended a SystemTime-only lease.

use std::cell::RefCell;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use x0ne_confidential::lease::CapabilityLease;

use crate::backend::TokenSink;

/// Wall-clock steps back larger than this, since the release, are refused.
pub const MAX_CLOCK_REGRESSION_SECS: u64 = 60;

/// Why the server will not compute: the message is the 503 body.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct LeaseExpired(pub String);

pub struct ServingLease {
    lease: CapabilityLease,
    /// The monotonic instant of the key release, paired with `issued_at_unix`.
    anchor: Instant,
    /// One computation at a time on one lane; the lease is judged once
    /// this is held. With lanes, as many computations as lanes run together.
    compute: std::sync::Mutex<()>,
    /// The platform's standing under Intel's live verdict, re-read while
    /// serving (`tcb_standing`): lost or stale, nothing computes either.
    standing: Option<std::sync::Arc<crate::tcb_standing::PlatformStanding>>,
    /// One answer at a time per lane, until its time is a size (`crate::padding`).
    turns: crate::padding::Turns,
}

fn wall_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl ServingLease {
    /// `anchor` is the `Instant` of the release that minted `lease`.
    pub fn new(lease: CapabilityLease, anchor: Instant) -> Self {
        Self {
            lease,
            anchor,
            compute: std::sync::Mutex::new(()),
            standing: None,
            turns: crate::padding::Turns::default(),
        }
    }

    /// The same lease, judged with the platform's standing too: a
    /// computation needs the key's window AND a live verdict on the
    /// platform ([`crate::tcb_standing::PlatformStanding::check`]).
    #[must_use]
    pub fn on(mut self, standing: std::sync::Arc<crate::tcb_standing::PlatformStanding>) -> Self {
        self.standing = Some(standing);
        self
    }

    /// The same lease, its turns and its refusals on sizes of `tick`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn ticking(mut self, tick: crate::padding::Tick) -> Self {
        self.turns = crate::padding::Turns::every(tick);
        self
    }

    /// The same lease with `lanes` turns at once, started on tick edges
    /// ([`crate::padding::Turns::with_lanes`]): that many computations run
    /// together, for an engine that serves them in one step.
    #[must_use]
    pub fn with_lanes(mut self, lanes: usize) -> Self {
        self.turns = crate::padding::Turns::lanes_at(lanes, self.turns.tick());
        self
    }

    /// The tick of the time padding: of the turns, and of what is refused
    /// before one.
    pub fn tick(&self) -> crate::padding::Tick {
        self.turns.tick()
    }

    /// When a stream refused before its turn leaves, asked at `asked`: the
    /// floor after the edge its turn would have started on, as a refusal
    /// decided in that turn leaves ([`crate::padding::Turns::next_edge`]). With
    /// lanes, a turn starts on an edge, and so does the floor; without, it is
    /// the floor after `asked`.
    pub fn refusal_at(&self, asked: tokio::time::Instant) -> crate::padding::Leaves {
        crate::padding::Leaves::floor_after(self.turns.next_edge(asked), self.tick())
    }

    /// The computations it lets run at once: 1 without lanes.
    pub fn lanes(&self) -> usize {
        self.turns.lanes()
    }

    /// Whether its turns start on tick edges: with lanes.
    pub fn on_edges(&self) -> bool {
        self.turns.on_edges()
    }

    /// The model's next turn, taken before a chat computes. A stream holds
    /// it past its generation until its time is a size, so that the next
    /// one starts then; a whole answer gives it back when it leaves.
    pub async fn take_turn(&self) -> crate::padding::Turn {
        self.turns.take().await
    }

    /// The edge a turn asked for at `at` begins on
    /// ([`crate::padding::Turns::next_edge`]).
    pub fn next_edge(&self, at: tokio::time::Instant) -> tokio::time::Instant {
        self.turns.next_edge(at)
    }

    /// The turn of a request that arrived at `arrived`, begun on the edge
    /// after it, no lane yet ([`crate::padding::Turns::from_edge`]).
    pub fn turn_from(&self, arrived: tokio::time::Instant) -> crate::padding::Turn {
        self.turns.from_edge(arrived)
    }

    /// A lane for `turn` before it computes ([`crate::padding::Turns::lane`]).
    pub async fn lane(&self, turn: &mut crate::padding::Turn) {
        self.turns.lane(turn).await;
    }

    /// A lane for a whole answer's `turn`, which computes as soon as one is
    /// free ([`crate::padding::Turns::lane_at_once`]).
    pub async fn lane_at_once(&self, turn: &mut crate::padding::Turn) {
        self.turns.lane_at_once(turn).await;
    }

    pub fn lease(&self) -> &CapabilityLease {
        &self.lease
    }

    /// What the platform's last verdict said about its patch level, for the
    /// receipt of the answer being computed; `None` without a standing.
    pub fn tcb_disclosure(&self) -> Option<crate::tcb_disclosure::TcbDisclosure> {
        self.standing.as_ref().and_then(|s| s.disclosure())
    }

    /// Live now, by both clocks.
    pub fn check(&self) -> Result<(), LeaseExpired> {
        self.check_at(wall_unix(), Instant::now())
    }

    /// Live at `wall` (unix seconds) and `mono`: the stricter clock wins.
    pub fn check_at(&self, wall: u64, mono: Instant) -> Result<(), LeaseExpired> {
        let l = &self.lease;
        let window = l.expires_at_unix.saturating_sub(l.issued_at_unix);
        let elapsed = mono.saturating_duration_since(self.anchor);
        let restart = "restart to re-attest; nothing is served on a stale proof";
        if elapsed >= Duration::from_secs(window) {
            return Err(LeaseExpired(format!(
                "the attestation this server was admitted on expired: {}s of its {window}s \
                 have run on the monotonic clock; {restart}",
                elapsed.as_secs()
            )));
        }
        if !l.is_live(wall) {
            return Err(LeaseExpired(format!(
                "the attestation this server was admitted on expired at {} (unix); {restart}",
                l.expires_at_unix
            )));
        }
        let expected = l.issued_at_unix.saturating_add(elapsed.as_secs());
        if wall.saturating_add(MAX_CLOCK_REGRESSION_SECS) < expected {
            return Err(LeaseExpired(format!(
                "the wall clock went back {}s since the key release; the lease is treated \
                 as expired; {restart}",
                expected - wall
            )));
        }
        // The key's window is open; the platform must still stand under
        // Intel's live verdict (`tcb_standing`), judged on the same clock.
        if let Some(standing) = &self.standing {
            standing.check(wall).map_err(|e| LeaseExpired(e.0))?;
        }
        Ok(())
    }

    /// Run `f` once no other computation runs (on one lane; with lanes, the
    /// turns bound how many run) and the lease is still live,
    /// handing it `sink` judged with the lease: at every step `f` asks it
    /// (`started`, `delta`, `alive`), the lease is checked again, and once it
    /// has ended the sink is gone for `f`, which stops there as for a reader
    /// who left. Its result is kept only if the lease was live at each of
    /// those steps and still is once `f` is done; otherwise the refusal of
    /// an expired lease, the one a computation that would start then gets.
    /// A generation that never asks its sink runs to its end, and is refused
    /// then. Blocking: call from `spawn_blocking`.
    pub fn run_live<R>(
        &self,
        sink: &mut dyn TokenSink,
        f: impl FnOnce(&mut dyn TokenSink) -> R,
    ) -> Result<R, LeaseExpired> {
        self.run_live_by(|| (wall_unix(), Instant::now()), sink, f)
    }

    /// [`Self::run_live`] on the clocks `now` reads: (unix seconds, monotonic).
    fn run_live_by<R>(
        &self,
        now: impl Fn() -> (u64, Instant),
        sink: &mut dyn TokenSink,
        f: impl FnOnce(&mut dyn TokenSink) -> R,
    ) -> Result<R, LeaseExpired> {
        let _one = (self.turns.lanes() == 1)
            .then(|| self.compute.lock().unwrap_or_else(|p| p.into_inner()));
        let live = || {
            let (wall, mono) = now();
            self.check_at(wall, mono)
        };
        live()?;
        let mut leased = Leased {
            sink,
            live: &live,
            ended: RefCell::new(None),
        };
        let ran = f(&mut leased);
        if let Some(ended) = leased.ended.into_inner() {
            return Err(ended);
        }
        live()?;
        Ok(ran)
    }
}

/// A computation's sink, judged with its lease ([`ServingLease::run_live`]):
/// gone once the lease has ended, which is kept for the run's refusal.
struct Leased<'a> {
    sink: &'a mut dyn TokenSink,
    live: &'a dyn Fn() -> Result<(), LeaseExpired>,
    /// Why the lease ended, from the first step that found it so.
    ended: RefCell<Option<LeaseExpired>>,
}

impl Leased<'_> {
    fn live(&self) -> bool {
        if self.ended.borrow().is_some() {
            return false;
        }
        match (self.live)() {
            Ok(()) => true,
            Err(ended) => {
                *self.ended.borrow_mut() = Some(ended);
                false
            }
        }
    }
}

impl TokenSink for Leased<'_> {
    fn started(&mut self) -> ControlFlow<()> {
        if !self.live() {
            return ControlFlow::Break(());
        }
        self.sink.started()
    }
    /// No text leaves past the lease.
    fn delta(&mut self, text: &str) -> ControlFlow<()> {
        if !self.live() {
            return ControlFlow::Break(());
        }
        self.sink.delta(text)
    }
    fn alive(&self) -> bool {
        self.live() && self.sink.alive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use x0ne_confidential::lease::LeaseProvenance;

    const T0: u64 = 1_800_000_000;

    fn lease(validity: u64) -> (ServingLease, Instant) {
        let anchor = Instant::now();
        let l = CapabilityLease::new("t", LeaseProvenance::Verification, T0, Some(validity), None);
        (ServingLease::new(l, anchor), anchor)
    }

    #[test]
    fn live_within_the_window_on_both_clocks() {
        let (s, a) = lease(3600);
        s.check_at(T0 + 10, a + Duration::from_secs(10)).unwrap();
    }

    /// A host that moves the guest clock back kept a SystemTime lease
    /// alive. The monotonic clock ends it anyway.
    #[test]
    fn a_wall_clock_held_back_does_not_extend_the_lease() {
        let (s, a) = lease(3600);
        let err = s
            .check_at(T0 + 100, a + Duration::from_secs(3600))
            .unwrap_err();
        assert!(err.0.contains("monotonic"), "{err}");
    }

    #[test]
    fn a_wall_clock_moved_back_past_the_tolerance_is_refused() {
        let (s, a) = lease(3600);
        let mono = a + Duration::from_secs(1000);
        s.check_at(T0 + 1000 - MAX_CLOCK_REGRESSION_SECS, mono)
            .unwrap();
        let err = s
            .check_at(T0 + 1000 - MAX_CLOCK_REGRESSION_SECS - 1, mono)
            .unwrap_err();
        assert!(err.0.contains("went back"), "{err}");
    }

    #[test]
    fn the_wall_clock_alone_still_ends_the_lease() {
        let (s, a) = lease(3600);
        let err = s
            .check_at(T0 + 3600, a + Duration::from_secs(5))
            .unwrap_err();
        assert!(err.0.contains("expired at"), "{err}");
    }

    /// SECURITY: the platform's standing bounds the computation like the
    /// key's window does. Lost after start-up (Intel's verdict turned), or
    /// not renewed within the collateral age limit, the lease refuses and
    /// nothing runs; a standing renewed in time computes.
    #[test]
    fn a_lease_on_a_lost_or_stale_standing_refuses_to_compute() {
        use crate::tcb::TcbPolicy;
        use crate::tcb_standing::{LiveFailure, PlatformStanding};
        // The production floor with an hour of collateral age: the key's
        // window (a day at most) stays open while the standing goes stale.
        let policy = TcbPolicy::tightened(None, Some(3600)).unwrap();
        let standing = std::sync::Arc::new(PlatformStanding::verified_at(T0, policy));
        let anchor = Instant::now();
        let l = CapabilityLease::new("t", LeaseProvenance::Verification, T0, Some(86_400), None);
        let s = ServingLease::new(l, anchor).on(standing.clone());
        s.check_at(T0 + 10, anchor + Duration::from_secs(10))
            .unwrap();
        // Stale: an hour and a second without a renewal, the key's window still open.
        let later = policy.max_collateral_age_secs + 1;
        let err = s
            .check_at(T0 + later, anchor + Duration::from_secs(later))
            .unwrap_err();
        assert!(err.0.contains("not renewed"), "{err}");
        standing.apply(T0 + later, Ok(()));
        s.check_at(T0 + later, anchor + Duration::from_secs(later))
            .unwrap();
        // Lost: Intel's verdict against the platform.
        standing.apply(
            T0 + later + 1,
            Err(LiveFailure::Refused(
                crate::tcb::TcbRejected::BelowEveryLevel,
            )),
        );
        let err = s
            .check_at(T0 + later + 2, anchor + Duration::from_secs(later + 2))
            .unwrap_err();
        assert!(
            err.0.contains("lost its standing") && err.0.contains("re-attest"),
            "{err}"
        );
        // Nothing renews it: a verdict in the platform's favour changes nothing.
        standing.apply(T0 + later + 3, Ok(()));
        assert!(s
            .check_at(T0 + later + 3, anchor + Duration::from_secs(later + 3))
            .is_err());
    }

    /// Whether two computations of `s` ran at once: each tells the other it
    /// started, then waits up to `wait` to hear the same.
    fn met(s: &ServingLease, anchor: Instant, wait: Duration) -> [bool; 2] {
        let (_, now) = clock(anchor);
        let (to_b, from_a) = std::sync::mpsc::channel();
        let (to_a, from_b) = std::sync::mpsc::channel();
        let side = |to: std::sync::mpsc::Sender<()>, from: std::sync::mpsc::Receiver<()>| {
            s.run_live_by(&now, &mut Reader::default(), move |_| {
                let _ = to.send(());
                from.recv_timeout(wait).is_ok()
            })
            .unwrap()
        };
        std::thread::scope(|scope| {
            let a = scope.spawn(|| side(to_b, from_b));
            let b = scope.spawn(|| side(to_a, from_a));
            [a.join().unwrap(), b.join().unwrap()]
        })
    }

    /// With lanes, as many computations run at once as there are lanes,
    /// each in its turn's lane; on one lane, the default, one after the
    /// other. A failure is lanes that wait for each other, every slot of a
    /// step held behind one answer, or a default that no longer does.
    #[test]
    fn lanes_compute_together_and_one_lane_one_at_a_time() {
        let (one, anchor) = lease(3600);
        assert_ne!(
            met(&one, anchor, Duration::from_millis(200)),
            [true, true],
            "one lane ran two computations at once"
        );
        let (lanes, anchor) = lease(3600);
        let lanes = lanes.with_lanes(2);
        assert_eq!(lanes.tick(), one.tick());
        assert_eq!(met(&lanes, anchor, Duration::from_secs(20)), [true, true]);
    }

    #[test]
    fn run_live_refuses_without_running_once_expired() {
        let l = CapabilityLease::new("t", LeaseProvenance::Verification, 1_000, Some(1), None);
        let s = ServingLease::new(l, Instant::now());
        let mut ran = false;
        assert!(s.run_live(&mut Reader::default(), |_| ran = true).is_err());
        assert!(!ran);
    }

    /// What `f`'s sink handed on, and how often it was asked.
    #[derive(Default)]
    struct Reader {
        started: usize,
        deltas: Vec<String>,
        gone: bool,
    }

    impl TokenSink for Reader {
        fn started(&mut self) -> ControlFlow<()> {
            self.started += 1;
            ControlFlow::Continue(())
        }
        fn delta(&mut self, text: &str) -> ControlFlow<()> {
            self.deltas.push(text.into());
            ControlFlow::Continue(())
        }
        fn alive(&self) -> bool {
            !self.gone
        }
    }

    /// A clock the test moves: `T0 + secs` on the wall, `anchor + secs` on
    /// the monotonic clock.
    fn clock(
        anchor: Instant,
    ) -> (
        std::sync::Arc<std::sync::atomic::AtomicU64>,
        impl Fn() -> (u64, Instant),
    ) {
        let secs = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let read = secs.clone();
        let now = move || {
            let s = read.load(std::sync::atomic::Ordering::SeqCst);
            (T0 + s, anchor + Duration::from_secs(s))
        };
        (secs, now)
    }

    /// SECURITY: a generation that started under a live lease used to run
    /// to its budget and have its receipt signed past the lease. Its sink
    /// now tells it the lease ended at the next step it asks, nothing more
    /// leaves through it, and the run is the refusal of an expired lease.
    #[test]
    fn the_end_of_the_lease_during_a_run_stops_it_at_its_next_step() {
        use std::sync::atomic::Ordering::SeqCst;
        let (s, anchor) = lease(60);
        let (secs, now) = clock(anchor);
        let mut reader = Reader::default();
        let mut steps = 0;
        let ran = s.run_live_by(&now, &mut reader, |sink| {
            assert!(sink.started().is_continue());
            while sink.alive() {
                steps += 1;
                if sink.delta("t").is_break() {
                    break;
                }
                // The lease ends during the third step.
                if steps == 3 {
                    secs.store(60, SeqCst);
                }
            }
            "computed"
        });
        let err = ran.unwrap_err();
        assert!(
            err.0.contains("expired") && err.0.contains("re-attest"),
            "{err}"
        );
        assert_eq!(steps, 3, "stopped at the step after the end");
        assert_eq!(reader.deltas, ["t"; 3], "no text past the lease");
        assert_eq!(reader.started, 1);
        // Once ended, the sink stays gone whatever the clock says next.
        let mut reader = Reader::default();
        secs.store(0, SeqCst);
        let ran = s.run_live_by(&now, &mut reader, |sink| {
            secs.store(60, SeqCst);
            let gone = !sink.alive();
            secs.store(1, SeqCst);
            (
                gone,
                sink.alive(),
                sink.delta("t").is_break(),
                sink.started().is_break(),
            )
        });
        assert!(ran.is_err());
        assert!(reader.deltas.is_empty() && reader.started == 0);
    }

    /// SECURITY: a run whose lease ends after its last step, or that never
    /// asks its sink, is refused once done: its result, the completion a
    /// receipt would sign, is dropped.
    #[test]
    fn a_run_done_after_the_end_of_its_lease_is_refused() {
        use std::sync::atomic::Ordering::SeqCst;
        let (s, anchor) = lease(60);
        let (secs, now) = clock(anchor);
        let ran = s.run_live_by(&now, &mut Reader::default(), |_| {
            secs.store(60, SeqCst);
            "computed"
        });
        assert!(ran.unwrap_err().0.contains("expired"));
        // Live throughout: the result, and the sink as it was.
        secs.store(0, SeqCst);
        let mut reader = Reader::default();
        let ran = s.run_live_by(&now, &mut reader, |sink| {
            secs.store(59, SeqCst);
            assert!(sink.started().is_continue() && sink.alive());
            assert!(sink.delta("t").is_continue());
            "computed"
        });
        assert_eq!(ran.unwrap(), "computed");
        assert_eq!(reader.deltas, ["t"]);
        // A reader who left is still told: the lease adds, never removes.
        let mut gone = Reader {
            gone: true,
            ..Reader::default()
        };
        secs.store(0, SeqCst);
        let ran = s.run_live_by(&now, &mut gone, |sink| sink.alive());
        assert!(!ran.unwrap(), "the reader's own answer");
    }

    /// SECURITY: the platform's standing, lost during a run, stops it as the
    /// end of the key's window does.
    #[test]
    fn a_standing_lost_during_a_run_stops_it() {
        use crate::tcb::TcbPolicy;
        use crate::tcb_standing::{LiveFailure, PlatformStanding};
        let policy = TcbPolicy::tightened(None, Some(3600)).unwrap();
        let standing = std::sync::Arc::new(PlatformStanding::verified_at(T0, policy));
        let anchor = Instant::now();
        let l = CapabilityLease::new("t", LeaseProvenance::Verification, T0, Some(86_400), None);
        let s = ServingLease::new(l, anchor).on(standing.clone());
        let (_secs, now) = clock(anchor);
        let mut reader = Reader::default();
        let ran = s.run_live_by(&now, &mut reader, |sink| {
            assert!(sink.alive());
            standing.apply(
                T0,
                Err(LiveFailure::Refused(
                    crate::tcb::TcbRejected::BelowEveryLevel,
                )),
            );
            (sink.alive(), sink.delta("t").is_break())
        });
        let err = ran.unwrap_err();
        assert!(err.0.contains("lost its standing"), "{err}");
        assert!(reader.deltas.is_empty());
    }
}
