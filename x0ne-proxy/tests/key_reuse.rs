//! A verified TD key is reused while its evidence holds (`proxy::Reuse`), and no longer: until
//! the session's end less the SDK's guard, the age this proxy allows, the expiry of the GPU
//! verdict the key document carried, the first deadline of the collateral and the first deadline
//! the policy accepts past, whichever comes first; the age on a monotonic clock as well as on
//! the wall clock, from when the evidence was judged. A key whose evidence did not read whole is
//! reused for none and held to what did read; one whose deadline `verify_key` holds it to did not
//! read is used for nothing. The window is checked when a verification comes back and again
//! when a question is sealed. Many requests at once on an empty or expired entry share one
//! verification, and its refusal when it is one. A key in steady use is verified again ahead of
//! its end, off the requests' path, and never reused past its end when that fails.

use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use x0ne_proxy::proxy::{
    self, Evidence, Fut, KeyRefusal, KeySource, Lease, Opener, Reuse, TdKey, Unsealed,
    DEFAULT_KEY_MAX_AGE_SECS, MAX_KEY_MAX_AGE_SECS,
};
use x0ne_proxy::release;
use x0ne_sdk::attest::SESSION_EXPIRY_GUARD_SECS as GUARD;

const MODEL: &str = "m";
/// 2026-11-26T00:00:00Z, computed with `date -u -d`.
const T0: u64 = 1_795_651_200;
const FAR: u64 = T0 + 1_000_000;
/// Read as "at the end of the verification, after its fetches".
const AT_THE_END: u64 = u64::MAX;

/// A key source that counts its verifications; each hands out a key of the evidence set here,
/// judged on the test's clock.
struct Source {
    clock: Arc<AtomicU64>,
    asked: AtomicU64,
    session_expires_at_unix: AtomicU64,
    /// 0: a key document without a GPU verdict.
    gpu_verdict_expires_at_unix: AtomicU64,
    collateral_expires_at_unix: AtomicU64,
    reuse_expires_at_unix: AtomicU64,
    use_bounds_read: AtomicBool,
    all_read: AtomicBool,
    refuse: AtomicBool,
    /// The gateway's refusal (`KeyRefusal::Gateway`, 503) instead of a key.
    refuse_gateway: AtomicBool,
    delay_ms: AtomicU64,
    /// Verifications that returned a key.
    answered: AtomicU64,
    /// Seconds of the test's clock a verification takes: its key document and collateral fetched.
    takes_secs: AtomicU64,
    /// Seconds into the verification its evidence is judged at; [`AT_THE_END`]: after the fetches.
    judged_after_secs: AtomicU64,
    /// Milliseconds of real time the verification waits after it judged the evidence (the log's
    /// memory kept on disk): its key then says when it was judged ([`TdKey::judged_on`]).
    waits_after_judged_ms: AtomicU64,
    /// How many questions were sealed to its keys, the time the last was sealed at, and to which
    /// verification's key.
    seals: Arc<AtomicU64>,
    sealed_at: Arc<AtomicU64>,
    sealed_nth: Arc<AtomicU64>,
}

impl Source {
    fn new(
        clock: &Arc<AtomicU64>,
        session_expires_at_unix: u64,
        gpu_verdict_expires_at_unix: Option<u64>,
    ) -> Arc<Self> {
        Arc::new(Source {
            clock: clock.clone(),
            asked: AtomicU64::new(0),
            session_expires_at_unix: AtomicU64::new(session_expires_at_unix),
            gpu_verdict_expires_at_unix: AtomicU64::new(gpu_verdict_expires_at_unix.unwrap_or(0)),
            collateral_expires_at_unix: AtomicU64::new(FAR),
            reuse_expires_at_unix: AtomicU64::new(FAR),
            use_bounds_read: AtomicBool::new(true),
            all_read: AtomicBool::new(true),
            refuse: AtomicBool::default(),
            refuse_gateway: AtomicBool::default(),
            delay_ms: AtomicU64::new(0),
            answered: AtomicU64::new(0),
            takes_secs: AtomicU64::new(0),
            judged_after_secs: AtomicU64::new(AT_THE_END),
            waits_after_judged_ms: AtomicU64::new(0),
            seals: Arc::default(),
            sealed_at: Arc::default(),
            sealed_nth: Arc::default(),
        })
    }

    fn asked(&self) -> u64 {
        self.asked.load(Ordering::SeqCst)
    }

    fn seals(&self) -> u64 {
        self.seals.load(Ordering::SeqCst)
    }
}

struct Key {
    nth: u64,
    evidence: Evidence,
    judged_on: Option<std::time::Instant>,
    seals: Arc<AtomicU64>,
    sealed_at: Arc<AtomicU64>,
    sealed_nth: Arc<AtomicU64>,
}

impl KeySource for Source {
    fn key<'a>(&'a self, _model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        Box::pin(async move {
            let nth = self.asked.fetch_add(1, Ordering::SeqCst) + 1;
            let start = self.clock.load(Ordering::SeqCst);
            let delay = self.delay_ms.load(Ordering::SeqCst);
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            let takes = self.takes_secs.load(Ordering::SeqCst);
            if takes > 0 {
                self.clock.store(start + takes, Ordering::SeqCst);
            }
            if self.refuse.load(Ordering::SeqCst) {
                return Err(KeyRefusal::Unverified {
                    why: "the node's GPU evidence did not verify",
                    next: None,
                    detail: format!("verification {nth}"),
                });
            }
            if self.refuse_gateway.load(Ordering::SeqCst) {
                return Err(KeyRefusal::Gateway(proxy::Relayed {
                    status: 503,
                    retry_after: Some("3".into()),
                    body: format!("verification {nth}").into_bytes(),
                }));
            }
            let judged = match self.judged_after_secs.load(Ordering::SeqCst) {
                AT_THE_END => start + takes,
                after => start + after,
            };
            let gpu = self.gpu_verdict_expires_at_unix.load(Ordering::SeqCst);
            let waits = self.waits_after_judged_ms.load(Ordering::SeqCst);
            let judged_on = (waits > 0).then(std::time::Instant::now);
            if waits > 0 {
                tokio::time::sleep(Duration::from_millis(waits)).await;
            }
            self.answered.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(Key {
                nth,
                judged_on,
                evidence: Evidence {
                    verified_at_unix: judged,
                    session_expires_at_unix: self.session_expires_at_unix.load(Ordering::SeqCst),
                    gpu_verdict_expires_at_unix: (gpu != 0).then_some(gpu),
                    collateral_expires_at_unix: self
                        .collateral_expires_at_unix
                        .load(Ordering::SeqCst),
                    reuse_expires_at_unix: self.reuse_expires_at_unix.load(Ordering::SeqCst),
                    use_bounds_read: self.use_bounds_read.load(Ordering::SeqCst),
                    all_read: self.all_read.load(Ordering::SeqCst),
                },
                seals: self.seals.clone(),
                sealed_at: self.sealed_at.clone(),
                sealed_nth: self.sealed_nth.clone(),
            }) as Box<dyn TdKey>)
        })
    }
}

struct NotOpened;

impl Opener for NotOpened {
    fn open_verified(
        &self,
        _: &[u8],
        _: &str,
        _: u64,
    ) -> Result<(x0ne_sdk::e2e::Answer, Option<x0ne_sdk::receipt::Checked>), String> {
        Err("not opened in this test".into())
    }
}

impl TdKey for Key {
    /// Each verification's key is another: a TD's key, as its key document names it.
    fn session_pubkey(&self) -> [u8; 32] {
        [self.nth as u8; 32]
    }
    fn verified(&self) -> Value {
        json!({ "by": "the test", "nth": self.nth })
    }
    fn evidence(&self) -> Evidence {
        self.evidence
    }
    fn judged_on(&self) -> Option<std::time::Instant> {
        self.judged_on
    }
    fn seal(
        &self,
        body: &[u8],
        _: &[u8; 32],
        now: u64,
    ) -> Result<(Vec<u8>, Box<dyn Opener>), String> {
        self.seals.fetch_add(1, Ordering::SeqCst);
        self.sealed_at.store(now, Ordering::SeqCst);
        self.sealed_nth.store(self.nth, Ordering::SeqCst);
        Ok((body.to_vec(), Box::new(NotOpened)))
    }
}

/// A clock the test sets, the reuse that reads it, and a source on the same clock.
fn reuse_at(
    max_age_secs: u64,
    now: u64,
    session_expires_at_unix: u64,
    gpu_verdict_expires_at_unix: Option<u64>,
) -> (Reuse, Arc<Source>) {
    let clock = Arc::new(AtomicU64::new(now));
    let read = clock.clone();
    (
        Reuse::with_clock(max_age_secs, move || read.load(Ordering::SeqCst)),
        Source::new(&clock, session_expires_at_unix, gpu_verdict_expires_at_unix),
    )
}

fn nth(lease: &Lease) -> u64 {
    lease.key.verified()["nth"].as_u64().unwrap()
}

/// Which verification the key handed out at `now` came from.
async fn nth_at(reuse: &Reuse, source: &Source, now: u64) -> u64 {
    source.clock.store(now, Ordering::SeqCst);
    nth(&reuse.key(source, MODEL).await.expect("a key"))
}

fn evidence(session: u64, gpu: Option<u64>, collateral: u64) -> Evidence {
    Evidence {
        verified_at_unix: T0,
        session_expires_at_unix: session,
        gpu_verdict_expires_at_unix: gpu,
        collateral_expires_at_unix: collateral,
        reuse_expires_at_unix: u64::MAX,
        use_bounds_read: true,
        all_read: true,
    }
}

#[test]
fn a_key_is_valid_until_the_first_of_its_ends() {
    // The session's end, less the guard `verify_key` and `seal_chat` apply.
    let e = evidence(T0 + 200, Some(FAR), FAR);
    assert_eq!(proxy::valid_until(300, &e), T0 + 200 - GUARD);
    assert_eq!(proxy::evidence_until(&e), T0 + 200 - GUARD);
    // The age this proxy allows: the reuse's bound, not the evidence's.
    let e = evidence(FAR, Some(FAR), FAR);
    assert_eq!(proxy::valid_until(300, &e), T0 + 300);
    assert_eq!(proxy::evidence_until(&e), FAR - GUARD);
    assert_eq!(proxy::valid_until(300, &evidence(FAR, None, FAR)), T0 + 300);
    // The GPU verdict's expiry.
    let e = evidence(FAR, Some(T0 + 120), FAR);
    assert_eq!(proxy::valid_until(300, &e), T0 + 120);
    assert_eq!(proxy::evidence_until(&e), T0 + 120);
    // The first deadline of the collateral and its certificates.
    let e = evidence(FAR, Some(FAR), T0 + 90);
    assert_eq!(proxy::valid_until(300, &e), T0 + 90);
    assert_eq!(proxy::evidence_until(&e), T0 + 90);
    // A deadline the policy accepts past (an OCSP good gone stale under transparent): the
    // reuse's bound, not the evidence's.
    let e = Evidence {
        reuse_expires_at_unix: T0 + 80,
        ..evidence(FAR, Some(FAR), FAR)
    };
    assert_eq!(proxy::valid_until(300, &e), T0 + 80);
    assert_eq!(proxy::evidence_until(&e), FAR - GUARD);
    let e = Evidence {
        reuse_expires_at_unix: T0 - 1,
        ..evidence(FAR, Some(FAR), FAR)
    };
    assert_eq!(proxy::valid_until(300, &e), T0 - 1);
    assert_eq!(proxy::evidence_until(&e), FAR - GUARD);
    // A deadline the policy accepts past did not read: reused for none, and used within the
    // deadlines that did read, which bind as they would.
    let e = Evidence {
        all_read: false,
        ..evidence(FAR, Some(FAR), u64::MAX)
    };
    assert_eq!(proxy::valid_until(300, &e), T0);
    assert_eq!(proxy::evidence_until(&e), FAR - GUARD);
    let e = Evidence {
        all_read: false,
        ..evidence(FAR, Some(FAR), T0 + 1)
    };
    assert_eq!(proxy::evidence_until(&e), T0 + 1);
    let e = Evidence {
        all_read: false,
        ..evidence(FAR, Some(T0 + 2), FAR)
    };
    assert_eq!(proxy::evidence_until(&e), T0 + 2);
    // A deadline `verify_key` holds the evidence to did not read: used for nothing, its window
    // ends where it begins, whatever did read.
    for e in [
        evidence(FAR, Some(FAR), u64::MAX),
        evidence(FAR, Some(FAR), T0 + 1),
        evidence(FAR, None, FAR),
    ] {
        let e = Evidence {
            use_bounds_read: false,
            all_read: false,
            ..e
        };
        assert_eq!(proxy::evidence_until(&e), T0, "{e:?}");
        assert_eq!(proxy::valid_until(300, &e), T0, "{e:?}");
    }
    // Never later than any of them, and nothing overflows.
    assert_eq!(proxy::valid_until(0, &evidence(FAR, Some(FAR), FAR)), T0);
    let late = Evidence {
        verified_at_unix: u64::MAX - 1,
        ..evidence(u64::MAX, None, u64::MAX)
    };
    assert_eq!(proxy::valid_until(300, &late), u64::MAX - GUARD);
    assert_eq!(proxy::valid_until(300, &evidence(10, None, FAR)), 0);
    assert_eq!(GUARD, 60);
}

#[tokio::test]
async fn a_key_past_the_age_this_proxy_allows_is_verified_again_and_one_before_it_is_not() {
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    assert_eq!(nth_at(&reuse, &source, T0).await, 1);
    let held = reuse.key(&*source, MODEL).await.unwrap();
    assert!(held.reused);
    assert_eq!(
        (held.verified_at_unix, held.valid_until_unix),
        (T0, T0 + 300)
    );
    assert_eq!(nth_at(&reuse, &source, T0 + 299).await, 1);
    assert_eq!(source.asked(), 1);
    assert_eq!(nth_at(&reuse, &source, T0 + 300).await, 2);
    // The new key's age is counted from its own verification.
    assert_eq!(nth_at(&reuse, &source, T0 + 599).await, 2);
    assert_eq!(nth_at(&reuse, &source, T0 + 600).await, 3);
    assert_eq!(source.asked(), 3);
}

#[tokio::test]
async fn a_key_within_the_guard_of_its_sessions_end_is_verified_again_and_one_before_is_not() {
    let (reuse, source) = reuse_at(300, T0, T0 + 200, None);
    assert_eq!(nth_at(&reuse, &source, T0).await, 1);
    assert_eq!(nth_at(&reuse, &source, T0 + 200 - GUARD - 1).await, 1);
    // The next session's key, as the node's next TD serves it.
    source
        .session_expires_at_unix
        .store(T0 + 100_000, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0 + 200 - GUARD).await, 2);
    assert_eq!(source.asked(), 2);
}

#[tokio::test]
async fn a_key_past_its_gpu_verdicts_expiry_is_verified_again_and_one_before_is_not() {
    let (reuse, source) = reuse_at(300, T0, FAR, Some(T0 + 120));
    assert_eq!(nth_at(&reuse, &source, T0).await, 1);
    assert_eq!(nth_at(&reuse, &source, T0 + 119).await, 1);
    source
        .gpu_verdict_expires_at_unix
        .store(T0 + 3_600, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0 + 120).await, 2);
    assert_eq!(source.asked(), 2);
}

#[tokio::test]
async fn a_key_past_a_deadline_of_its_collateral_is_verified_again_and_one_before_is_not() {
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    // An OCSP response's nextUpdate, a TCB info's, a certificate's notAfter: the earliest.
    source
        .collateral_expires_at_unix
        .store(T0 + 90, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0).await, 1);
    assert_eq!(nth_at(&reuse, &source, T0 + 89).await, 1);
    source
        .collateral_expires_at_unix
        .store(T0 + 3_600, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0 + 90).await, 2);
    assert_eq!(source.asked(), 2);
}

#[tokio::test]
async fn a_key_whose_deadlines_do_not_read_is_used_for_its_request_and_reused_for_none() {
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    source.all_read.store(false, Ordering::SeqCst);
    for n in 1..=3 {
        let lease = reuse.key(&*source, MODEL).await.unwrap();
        assert_eq!((nth(&lease), lease.reused), (n, false));
        assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    }
    assert_eq!((source.asked(), source.seals()), (3, 3));
}

/// A key whose evidence did not read whole is held to the deadlines that did read: at the
/// hand-out to those who waited, and at the sealing. One whose deadline `verify_key` holds it to
/// did not read is handed to nobody: nothing allowed a time between a verification and its
/// sealing before keys were reused, so an unknown deadline is not taken to be later.
#[tokio::test]
async fn a_key_whose_evidence_did_not_read_whole_is_held_to_what_did_and_unread_use_bounds_to_none()
{
    // A CRL read as expiring 1 s after the verification; another part did not read.
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    source.all_read.store(false, Ordering::SeqCst);
    source
        .collateral_expires_at_unix
        .store(T0 + 1, Ordering::SeqCst);
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    assert!(!lease.reused);
    source.clock.store(T0 + 2, Ordering::SeqCst);
    match reuse.seal(&lease, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => assert_eq!((now, until), (T0 + 2, T0 + 1)),
        other => panic!("{other:?}"),
    }
    assert_eq!(source.seals(), 0);
    // Those who wait 2 s for that verification (its log memory kept, say) get a refusal, not
    // the key.
    source.clock.store(T0, Ordering::SeqCst);
    source.delay_ms.store(50, Ordering::SeqCst);
    source.takes_secs.store(2, Ordering::SeqCst);
    source.judged_after_secs.store(0, Ordering::SeqCst);
    let k = || reuse.key(&*source, MODEL);
    let (a, b, c, d) = tokio::join!(k(), k(), k(), k());
    for got in [a, b, c, d].map(|r| r.map(drop)) {
        assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    }
    assert_eq!((source.asked(), source.seals()), (2, 0));

    // Nothing read binds early, and what did not read is a deadline the policy accepts past:
    // used within the deadlines that read, for its own request.
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    source.all_read.store(false, Ordering::SeqCst);
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    source.clock.store(T0 + 3_600, Ordering::SeqCst);
    assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    assert_eq!(source.seals(), 1);

    // A deadline `verify_key` holds the evidence to did not read: refused at once, to the one
    // who asked and to those who waited, at the very time of the verification; nothing sealed,
    // and the next request verifies again.
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    source.all_read.store(false, Ordering::SeqCst);
    source.use_bounds_read.store(false, Ordering::SeqCst);
    let got = reuse.key(&*source, MODEL).await.map(drop);
    assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    source.delay_ms.store(50, Ordering::SeqCst);
    let k = || reuse.key(&*source, MODEL);
    let (a, b, c, d) = tokio::join!(k(), k(), k(), k());
    for got in [a, b, c, d].map(|r| r.map(drop)) {
        assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    }
    assert_eq!((source.asked(), source.seals()), (2, 0));
    assert_eq!(source.clock.load(Ordering::SeqCst), T0);
}

/// A deadline the policy accepts past (an OCSP good gone stale under transparent, a rated
/// collateral's window) stops the reuse and nothing else: the key is used for the request that
/// verified it, and the next request verifies again.
#[tokio::test]
async fn a_key_past_a_deadline_the_policy_accepts_past_is_used_for_its_request_and_not_reused() {
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    source.reuse_expires_at_unix.store(T0 - 1, Ordering::SeqCst);
    for n in 1..=2 {
        let lease = reuse.key(&*source, MODEL).await.unwrap();
        assert_eq!((nth(&lease), lease.reused), (n, false));
        assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    }
    assert_eq!((source.asked(), source.seals()), (2, 2));
    // Ahead: reused until it, verified again at it.
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    source
        .reuse_expires_at_unix
        .store(T0 + 50, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0).await, 1);
    assert_eq!(nth_at(&reuse, &source, T0 + 49).await, 1);
    assert_eq!(nth_at(&reuse, &source, T0 + 50).await, 2);
}

#[tokio::test]
async fn a_clock_wound_back_behind_the_verification_does_not_lengthen_the_keys_life() {
    let (reuse, source) = reuse_at(300, T0, FAR, None);
    assert_eq!(nth_at(&reuse, &source, T0).await, 1);
    assert_eq!(nth_at(&reuse, &source, T0 - 1).await, 2);
    assert_eq!(source.asked(), 2);
}

/// Measured on 2026-11-26 before the monotonic clock: a wall clock set back 200 s after 250 s
/// kept a key of a 300 s age for nearly 500 s. The age is also counted on a monotonic clock, and
/// the key is out when either clock says so.
#[tokio::test]
async fn a_wall_clock_set_back_does_not_lengthen_the_age_counted_on_the_monotonic_clock() {
    let wall = Arc::new(AtomicU64::new(T0));
    let mono = Arc::new(AtomicU64::new(1_000));
    let reuse = {
        let (w, m) = (wall.clone(), mono.clone());
        Reuse::with_clocks(
            300,
            move || w.load(Ordering::SeqCst),
            move || Duration::from_secs(m.load(Ordering::SeqCst)),
        )
    };
    let source = Source::new(&wall, FAR, Some(FAR));
    let at = |w: u64, m: u64| {
        wall.store(w, Ordering::SeqCst);
        mono.store(m, Ordering::SeqCst);
    };
    at(T0, 1_000);
    assert_eq!(nth(&reuse.key(&*source, MODEL).await.unwrap()), 1);
    at(T0 + 250, 1_250);
    assert_eq!(nth(&reuse.key(&*source, MODEL).await.unwrap()), 1);
    // The wall clock set back 200 s: the key is 250 s old all the same.
    at(T0 + 50, 1_250);
    assert_eq!(nth(&reuse.key(&*source, MODEL).await.unwrap()), 1);
    at(T0 + 99, 1_299);
    assert_eq!(nth(&reuse.key(&*source, MODEL).await.unwrap()), 1);
    // 300 s of monotonic time: out, though the wall clock says 100.
    at(T0 + 100, 1_300);
    assert_eq!(nth(&reuse.key(&*source, MODEL).await.unwrap()), 2);
    // And the wall clock alone says so too: past the new key's valid_until.
    at(T0 + 400, 1_301);
    assert_eq!(nth(&reuse.key(&*source, MODEL).await.unwrap()), 3);
    assert_eq!(source.asked(), 3);
}

/// Measured on 2026-11-26: a key handed to the request that verified it was held to the wall clock
/// alone, so a wall clock set back 60 s gave it 60 s more. Its first use is bounded on the
/// monotonic clock as well, by the window its evidence had when it was judged.
#[tokio::test]
async fn a_wall_clock_set_back_does_not_lengthen_the_first_use_of_a_fresh_key() {
    let wall = Arc::new(AtomicU64::new(T0));
    let mono = Arc::new(AtomicU64::new(1_000));
    let reuse = {
        let (w, m) = (wall.clone(), mono.clone());
        Reuse::with_clocks(
            300,
            move || w.load(Ordering::SeqCst),
            move || Duration::from_secs(m.load(Ordering::SeqCst)),
        )
    };
    let source = Source::new(&wall, FAR, Some(FAR));
    // Its evidence holds 60 s, for its own request only.
    source
        .collateral_expires_at_unix
        .store(T0 + 60, Ordering::SeqCst);
    source.all_read.store(false, Ordering::SeqCst);
    let at = |w: u64, m: u64| {
        wall.store(w, Ordering::SeqCst);
        mono.store(m, Ordering::SeqCst);
    };
    at(T0, 1_000);
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    assert!(!lease.reused);
    at(T0 + 59, 1_059);
    assert!(reuse.holds(&lease).is_ok());
    // 119 s pass; the wall clock was set back 60 s on the way: it says 59.
    at(T0 + 59, 1_119);
    match reuse.seal(&lease, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => assert_eq!((now, until), (T0 + 59, T0 + 60)),
        other => panic!("{other:?}"),
    }
    assert_eq!(source.seals(), 0);
    // So with every deadline read.
    source.all_read.store(true, Ordering::SeqCst);
    at(T0 + 200, 2_000);
    source
        .collateral_expires_at_unix
        .store(T0 + 260, Ordering::SeqCst);
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    assert!(!lease.reused);
    at(T0 + 259, 2_119);
    assert!(matches!(
        reuse.seal(&lease, b"q", &[0; 32]).map(drop),
        Err(Unsealed::WindowClosed { .. })
    ));
    assert_eq!(source.seals(), 0);
}

/// The window of a fresh key is counted on the monotonic clock from when its evidence was judged,
/// not from when the verification hands the key over: a verification that waits 1.2 s after it
/// judged an evidence that held 1 s hands its key to nobody, whatever the wall clock says.
#[tokio::test]
async fn the_first_use_is_counted_from_when_the_evidence_was_judged() {
    let wall = Arc::new(AtomicU64::new(T0));
    let origin = std::time::Instant::now();
    let reuse = {
        let w = wall.clone();
        Reuse::with_clocks(
            300,
            move || w.load(Ordering::SeqCst),
            move || origin.elapsed(),
        )
    };
    let source = Source::new(&wall, FAR, Some(FAR));
    source
        .collateral_expires_at_unix
        .store(T0 + 1, Ordering::SeqCst);
    source.waits_after_judged_ms.store(1_200, Ordering::SeqCst);
    let got = reuse.key(&*source, MODEL).await.map(drop);
    assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    assert_eq!(wall.load(Ordering::SeqCst), T0);
    // Without the wait, the key is the request's.
    source.waits_after_judged_ms.store(0, Ordering::SeqCst);
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    assert_eq!((source.asked(), source.seals()), (2, 1));
}

#[tokio::test]
async fn an_age_of_zero_verifies_for_every_request() {
    let (reuse, source) = reuse_at(0, T0, FAR, None);
    for n in 1..=3 {
        let lease = reuse.key(&*source, MODEL).await.unwrap();
        assert_eq!((nth(&lease), lease.reused), (n, false));
        // The request that verified the key seals to it.
        assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    }
    assert_eq!(source.seals(), 3);
}

/// Measured on 2026-11-26 before the time was read after the fetches: a verification of 2 s
/// under an age of 1 s made a key outside its window before anyone used it. The evidence is
/// judged after its fetches, and the age counted from there: the key is the request's, then
/// reused for 1 s.
#[tokio::test]
async fn a_verification_slower_than_the_age_allowed_hands_out_a_key_judged_after_its_fetches() {
    let (reuse, source) = reuse_at(1, T0, FAR, Some(FAR));
    source.takes_secs.store(2, Ordering::SeqCst);
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    assert_eq!(source.clock.load(Ordering::SeqCst), T0 + 2);
    assert_eq!(
        (lease.reused, lease.verified_at_unix, lease.valid_until_unix),
        (false, T0 + 2, T0 + 3)
    );
    assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    assert_eq!(source.sealed_at.load(Ordering::SeqCst), T0 + 2);
    source.takes_secs.store(0, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0 + 2).await, 1);
    assert_eq!(nth_at(&reuse, &source, T0 + 3).await, 2);
}

/// What the waiters of a verification whose evidence ran out during it get: a refusal, never
/// the key; and the next request verifies again.
async fn ran_out_during_the_verification(reuse: &Reuse, source: &Source) {
    // The verification takes 10 s; its evidence was judged 4 s in, before a deadline 8 s in.
    source.takes_secs.store(10, Ordering::SeqCst);
    source.judged_after_secs.store(4, Ordering::SeqCst);
    match reuse.key(source, MODEL).await.map(|l| nth(&l)) {
        Err(KeyRefusal::Unverified {
            why,
            next: None,
            detail,
        }) => {
            assert_eq!(why, "the node's proof ran out while it was verified");
            assert!(detail.contains(&format!("it is {}", T0 + 10)), "{detail}");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(source.seals(), 0);
    source.takes_secs.store(0, Ordering::SeqCst);
    source.judged_after_secs.store(AT_THE_END, Ordering::SeqCst);
}

#[tokio::test]
async fn a_gpu_verdict_that_expires_during_the_verification_hands_its_key_to_nobody() {
    let (reuse, source) = reuse_at(300, T0, FAR, Some(T0 + 8));
    ran_out_during_the_verification(&reuse, &source).await;
    source
        .gpu_verdict_expires_at_unix
        .store(T0 + 3_600, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0 + 10).await, 2);
}

#[tokio::test]
async fn a_collateral_deadline_that_passes_during_the_verification_hands_its_key_to_nobody() {
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    source
        .collateral_expires_at_unix
        .store(T0 + 8, Ordering::SeqCst);
    ran_out_during_the_verification(&reuse, &source).await;
    source
        .collateral_expires_at_unix
        .store(T0 + 3_600, Ordering::SeqCst);
    assert_eq!(nth_at(&reuse, &source, T0 + 10).await, 2);
}

/// Before 2026-11-26 the window was checked at the lookup, never at the sealing.
#[tokio::test]
async fn a_key_that_leaves_its_window_between_its_lookup_and_its_sealing_is_not_sealed_to() {
    // Reused: its age runs out.
    let (reuse, source) = reuse_at(300, T0, FAR, Some(FAR));
    assert_eq!(nth_at(&reuse, &source, T0).await, 1);
    source.clock.store(T0 + 299, Ordering::SeqCst);
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    assert!(lease.reused);
    assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    assert_eq!(source.seals(), 1);
    source.clock.store(T0 + 300, Ordering::SeqCst);
    match reuse.seal(&lease, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => {
            assert_eq!((now, until), (T0 + 300, T0 + 300))
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(source.seals(), 1);

    // Just verified, under an age of 0: its evidence runs out (the GPU verdict).
    let (reuse, source) = reuse_at(0, T0, FAR, Some(T0 + 5));
    let lease = reuse.key(&*source, MODEL).await.unwrap();
    assert!(!lease.reused);
    source.clock.store(T0 + 4, Ordering::SeqCst);
    assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    source.clock.store(T0 + 5, Ordering::SeqCst);
    match reuse.seal(&lease, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => assert_eq!((now, until), (T0 + 5, T0 + 5)),
        other => panic!("{other:?}"),
    }
    assert_eq!(source.seals(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sixteen_requests_at_once_share_one_verification_and_its_refusal_when_it_is_one() {
    let (reuse, source) = reuse_at(300, T0, FAR, None);
    source.delay_ms.store(300, Ordering::SeqCst);
    let reuse = Arc::new(reuse);
    let all = |reuse: &Arc<Reuse>, source: &Arc<Source>| {
        let asks: Vec<_> = (0..16)
            .map(|_| {
                let (reuse, source) = (reuse.clone(), source.clone());
                tokio::spawn(async move { reuse.key(&*source, MODEL).await })
            })
            .collect();
        async move {
            let mut out = Vec::new();
            for a in asks {
                out.push(a.await.unwrap());
            }
            out
        }
    };
    // A refusal: one verification, the same refusal to the sixteen, and nothing kept of it.
    source.refuse.store(true, Ordering::SeqCst);
    for r in all(&reuse, &source).await {
        match r.map(drop) {
            Err(KeyRefusal::Unverified {
                why,
                next: None,
                detail,
            }) => {
                assert_eq!(why, "the node's GPU evidence did not verify");
                assert_eq!(detail, "verification 1");
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(source.asked(), 1);
    // A key: one verification again, the same key to the sixteen.
    source.refuse.store(false, Ordering::SeqCst);
    for r in all(&reuse, &source).await {
        assert_eq!(nth(&r.unwrap()), 2);
    }
    assert_eq!(source.asked(), 2);
}

#[tokio::test]
async fn forgetting_a_key_forgets_that_one_and_not_the_one_verified_since() {
    let (reuse, source) = reuse_at(300, T0, FAR, None);
    let first = reuse.key(&*source, MODEL).await.unwrap();
    reuse.forget(MODEL, &first.verified);
    let second = reuse.key(&*source, MODEL).await.unwrap();
    assert_eq!(source.asked(), 2);
    assert_eq!((nth(&first), nth(&second)), (1, 2));
    // Another request the old key's refusal reached later: the new key stays.
    reuse.forget(MODEL, &first.verified);
    reuse.forget("another-model", &second.verified);
    assert!(Arc::ptr_eq(
        &second.verified,
        &reuse.key(&*source, MODEL).await.unwrap().verified
    ));
    assert_eq!(source.asked(), 2);
}

// ── Verified again ahead of its end ─────────────────────────────────

/// A request at `now` as the proxy makes one: its key, and how long it waited for it; the
/// verification begun ahead of the key's end, when one was, run to its end by a task of its own
/// before the clock moves on, as the proxy's task runs it.
async fn ask_at(
    reuse: &Arc<Reuse>,
    source: &Arc<Source>,
    now: u64,
) -> (Result<Lease, KeyRefusal>, Duration, bool) {
    source.clock.store(now, Ordering::SeqCst);
    let t = std::time::Instant::now();
    let got = reuse.key_ahead(&**source, MODEL).await;
    let took = t.elapsed();
    match got {
        Ok((lease, ahead)) => {
            let begun = ahead.is_some();
            if let Some(ahead) = ahead {
                let (reuse, source) = (reuse.clone(), source.clone());
                tokio::spawn(async move { reuse.refresh(&*source, ahead).await })
                    .await
                    .unwrap();
            }
            (Ok(lease), took, begun)
        }
        Err(e) => (Err(e), took, false),
    }
}

fn arc_reuse_at(max_age_secs: u64) -> (Arc<Reuse>, Arc<Source>) {
    let (reuse, source) = reuse_at(max_age_secs, T0, FAR, Some(FAR));
    (Arc::new(reuse), source)
}

/// The lead: a fifth of the key's window, 60 s at most, and nothing for a window under 5 s; a
/// request before it begins nothing. `Reuse::key` (the other callers') begins nothing, ever.
#[tokio::test]
async fn a_verification_ahead_is_begun_in_the_last_fifth_of_the_keys_window_60_s_at_most() {
    for (age, before, at) in [(300, 239, 240), (100, 79, 80), (3_600, 3_539, 3_540)] {
        let (reuse, source) = arc_reuse_at(age);
        ask_at(&reuse, &source, T0).await.0.unwrap();
        assert!(!ask_at(&reuse, &source, T0 + before).await.2, "{age}");
        assert!(!ask_at(&reuse, &source, T0 + before).await.2, "{age}");
        // `key` alone, in the lead: nothing begun.
        source.clock.store(T0 + at, Ordering::SeqCst);
        assert!(reuse.key(&*source, MODEL).await.unwrap().reused);
        assert_eq!(source.asked(), 1, "{age}");
        assert!(ask_at(&reuse, &source, T0 + at).await.2, "{age}");
        assert_eq!(source.asked(), 2, "{age}");
    }
    // A window of 4 s: no lead, the key verified again on the path at its end, as before.
    let (reuse, source) = arc_reuse_at(4);
    ask_at(&reuse, &source, T0).await.0.unwrap();
    for t in 1..4 {
        assert!(!ask_at(&reuse, &source, T0 + t).await.2, "+{t}");
    }
    assert_eq!(source.asked(), 1);
    assert!(!ask_at(&reuse, &source, T0 + 4).await.0.unwrap().reused);
    assert_eq!(source.asked(), 2);
}

/// A verification ahead that the gateway refuses (an error status, unreachable) leaves the key in
/// use until its own end, and never past it; no other verification is begun ahead for that key.
/// At its end the next request verifies on its path, as before, and gets the refusal while the
/// gateway refuses.
#[tokio::test]
async fn a_verification_ahead_the_gateway_refuses_never_keeps_the_key_past_its_end() {
    let (reuse, source) = arc_reuse_at(300);
    ask_at(&reuse, &source, T0).await.0.unwrap();
    source.refuse_gateway.store(true, Ordering::SeqCst);
    let (lease, _, begun) = ask_at(&reuse, &source, T0 + 250).await;
    assert!(begun);
    assert_eq!(nth(&lease.unwrap()), 1);
    assert_eq!(source.asked(), 2);
    let mut held = None;
    for t in [260, 290, 299] {
        let (lease, _, begun) = ask_at(&reuse, &source, T0 + t).await;
        let lease = lease.unwrap();
        assert_eq!((nth(&lease), lease.reused, begun), (1, true, false), "+{t}");
        held = Some(lease);
    }
    assert_eq!(source.asked(), 2);
    // Not sealed to past its end.
    let held = held.unwrap();
    source.clock.store(T0 + 300, Ordering::SeqCst);
    match reuse.seal(&held, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => {
            assert_eq!((now, until), (T0 + 300, T0 + 300))
        }
        other => panic!("{other:?}"),
    }
    match ask_at(&reuse, &source, T0 + 300).await.0.map(drop) {
        Err(KeyRefusal::Gateway(r)) => assert_eq!(r.status, 503),
        other => panic!("{other:?}"),
    }
    assert_eq!(source.asked(), 3);
    source.refuse_gateway.store(false, Ordering::SeqCst);
    let lease = ask_at(&reuse, &source, T0 + 301).await.0.unwrap();
    assert_eq!((nth(&lease), lease.reused), (4, false));
}

/// A verification ahead whose documents do not verify ends the key in use at once: what a
/// verification sees now is not overridden by one 4 minutes older. Nothing more is sealed to it,
/// even by a request that held it before the refusal. The next request verifies on its path, and
/// is refused while the node does not verify.
#[tokio::test]
async fn a_verification_ahead_that_does_not_verify_ends_the_key_in_use_at_once() {
    let (reuse, source) = arc_reuse_at(300);
    ask_at(&reuse, &source, T0).await.0.unwrap();
    source.refuse.store(true, Ordering::SeqCst);
    // Handed out before the verification ahead was refused, and sealed to then.
    let (lease, _, begun) = ask_at(&reuse, &source, T0 + 250).await;
    assert!(begun);
    let lease = lease.unwrap();
    assert_eq!(nth(&lease), 1);
    // The refusal is in (`ask_at` ran the verification ahead): a request that held the key
    // before it seals nothing to it now (a review's finding, 2026-12-02).
    let seals = source.seals();
    match reuse.seal(&lease, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => {
            assert_eq!((now, until), (T0 + 250, T0 + 250))
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(source.seals(), seals);
    match ask_at(&reuse, &source, T0 + 251).await.0.map(|l| nth(&l)) {
        Err(KeyRefusal::Unverified { detail, .. }) => assert_eq!(detail, "verification 3"),
        other => panic!("{other:?}"),
    }
    source.refuse.store(false, Ordering::SeqCst);
    let lease = ask_at(&reuse, &source, T0 + 252).await.0.unwrap();
    assert_eq!((nth(&lease), lease.reused), (4, false));
}

/// The same when the key was forgotten while the verification ahead ran (a request the node
/// refused, [`Reuse::forget`]), and that verification took its place: its refusal ends the
/// forgotten key too, for a request that held it (a review's finding,
/// 2026-12-02).
#[tokio::test]
async fn a_verification_ahead_that_took_a_forgotten_keys_place_and_does_not_verify_ends_that_key() {
    let (reuse, source) = arc_reuse_at(300);
    let old = ask_at(&reuse, &source, T0).await.0.unwrap();
    source.clock.store(T0 + 250, Ordering::SeqCst);
    let (held, ahead) = reuse.key_ahead(&*source, MODEL).await.unwrap();
    let ahead = ahead.expect("begun in the lead");
    assert!(Arc::ptr_eq(&held.verified, &old.verified));
    source.refuse.store(true, Ordering::SeqCst);
    source.delay_ms.store(300, Ordering::SeqCst);
    let task = {
        let (reuse, source) = (reuse.clone(), source.clone());
        tokio::spawn(async move { reuse.refresh(&*source, ahead).await })
    };
    reuse.forget(MODEL, &old.verified);
    task.await.unwrap();
    let seals = source.seals();
    match reuse.seal(&held, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => {
            assert_eq!((now, until), (T0 + 250, T0 + 250))
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(source.seals(), seals);
    // The next request verifies again.
    source.refuse.store(false, Ordering::SeqCst);
    source.delay_ms.store(0, Ordering::SeqCst);
    let lease = ask_at(&reuse, &source, T0 + 251).await.0.unwrap();
    assert_eq!((nth(&lease), lease.reused), (3, false));
}

/// The TD's key changed (another key document, another session key): the verification ahead
/// verifies the new key, and the requests after it are sealed to that one, not the old.
#[tokio::test]
async fn a_key_the_td_changed_is_verified_ahead_and_the_next_requests_are_sealed_to_it() {
    let (reuse, source) = arc_reuse_at(300);
    let old = ask_at(&reuse, &source, T0).await.0.unwrap();
    let (lease, _, begun) = ask_at(&reuse, &source, T0 + 250).await;
    assert!(begun);
    assert_eq!(nth(&lease.unwrap()), 1);
    let new = ask_at(&reuse, &source, T0 + 251).await.0.unwrap();
    assert_eq!((nth(&new), new.reused), (2, true));
    assert_ne!(new.key.session_pubkey(), old.key.session_pubkey());
    assert_eq!(new.verified_at_unix, T0 + 250);
    assert!(reuse.seal(&new, b"q", &[0; 32]).is_ok());
    assert_eq!(source.sealed_nth.load(Ordering::SeqCst), 2);
    // Its window runs from its own verification.
    assert_eq!(nth(&ask_at(&reuse, &source, T0 + 549).await.0.unwrap()), 2);
}

/// A key verified ahead that is reused no longer than the one in use (both bound by the same
/// collateral deadline) does not take its place, and no other verification is begun ahead for
/// that one: else each would be due at once, and the node asked again and again for nothing. At
/// the end the next request verifies on its path, as before.
#[tokio::test]
async fn a_key_verified_ahead_that_ends_no_later_takes_no_place_and_nothing_more_is_begun() {
    let (reuse, source) = arc_reuse_at(300);
    source
        .collateral_expires_at_unix
        .store(T0 + 250, Ordering::SeqCst);
    let first = ask_at(&reuse, &source, T0).await.0.unwrap();
    assert_eq!(first.valid_until_unix, T0 + 250);
    // A window of 250 s: a lead of 50 s.
    assert!(!ask_at(&reuse, &source, T0 + 199).await.2);
    assert!(ask_at(&reuse, &source, T0 + 200).await.2);
    assert_eq!(source.asked(), 2);
    for t in [201, 230, 240, 248, 249] {
        let (lease, _, begun) = ask_at(&reuse, &source, T0 + t).await;
        let lease = lease.unwrap();
        assert_eq!((nth(&lease), begun), (1, false), "+{t}");
    }
    assert_eq!(source.asked(), 2);
    source
        .collateral_expires_at_unix
        .store(T0 + 3_600, Ordering::SeqCst);
    let lease = ask_at(&reuse, &source, T0 + 250).await.0.unwrap();
    assert_eq!((nth(&lease), lease.reused), (3, false));
}

/// One verification per model at a time, as before: requests that find the key ended while the
/// verification begun ahead has not ended wait for that one, the proxy's task included, and
/// begin no other; so do they when the old key is forgotten (its TD refused a request sealed to
/// it).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_after_the_keys_end_wait_for_the_verification_begun_ahead_and_begin_no_other() {
    for forgotten in [false, true] {
        let (reuse, source) = arc_reuse_at(300);
        let old = ask_at(&reuse, &source, T0).await.0.unwrap();
        source.clock.store(T0 + 250, Ordering::SeqCst);
        let (_, ahead) = reuse.key_ahead(&*source, MODEL).await.unwrap();
        let ahead = ahead.expect("begun in the lead");
        source.delay_ms.store(300, Ordering::SeqCst);
        let task = {
            let (reuse, source) = (reuse.clone(), source.clone());
            tokio::spawn(async move { reuse.refresh(&*source, ahead).await })
        };
        if forgotten {
            reuse.forget(MODEL, &old.verified);
        } else {
            source.clock.store(T0 + 300, Ordering::SeqCst);
        }
        let asks: Vec<_> = (0..8)
            .map(|_| {
                let (reuse, source) = (reuse.clone(), source.clone());
                tokio::spawn(async move { reuse.key(&*source, MODEL).await })
            })
            .collect();
        for a in asks {
            assert_eq!(nth(&a.await.unwrap().unwrap()), 2, "forgotten {forgotten}");
        }
        task.await.unwrap();
        assert_eq!(source.asked(), 2, "forgotten {forgotten}");
    }
}

/// The proxy's task that runs a verification ahead may never run: whoever needs a key once the
/// old one ended runs it, as it runs any verification it waits for.
#[tokio::test]
async fn a_verification_ahead_no_task_ran_is_run_by_the_first_request_that_needs_it() {
    let (reuse, source) = arc_reuse_at(300);
    ask_at(&reuse, &source, T0).await.0.unwrap();
    source.clock.store(T0 + 250, Ordering::SeqCst);
    let (_, ahead) = reuse.key_ahead(&*source, MODEL).await.unwrap();
    drop(ahead.expect("begun in the lead"));
    assert_eq!(source.asked(), 1);
    let lease = ask_at(&reuse, &source, T0 + 300).await.0.unwrap();
    assert_eq!((nth(&lease), lease.reused), (2, false));
    assert_eq!(source.asked(), 2);
}

/// A key source the test keeps a hand on, given to a proxy.
struct Shared(Arc<Source>);

impl KeySource for Shared {
    fn key<'a>(&'a self, model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        self.0.key(model)
    }
}

// ── The GPU verdict's expiry, read in the document `verify_key` accepted ────

const B64URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn b64url(bytes: &[u8]) -> String {
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().fold(0u32, |n, b| (n << 8) | u32::from(*b)) << (8 * (3 - chunk.len()));
        for i in 0..=chunk.len() {
            out.push(B64URL[((n >> (18 - 6 * i)) & 63) as usize] as char);
        }
    }
    out
}

/// A token of NRAS's shape with these claims; its signature is `verify_key`'s to check.
fn token(claims: Value) -> String {
    format!(
        "{}.{}.{}",
        b64url(br#"{"alg":"ES384","kid":"k"}"#),
        b64url(claims.to_string().as_bytes()),
        b64url(&[7u8; 96])
    )
}

/// NRAS's answer as a key document carries it: `[["JWT", <overall>], {"GPU-0": <token>, ..}]`.
fn nras_answer(overall_exp: Value, per_gpu_exp: &[Value]) -> String {
    let per_gpu: serde_json::Map<String, Value> = per_gpu_exp
        .iter()
        .enumerate()
        .map(|(i, exp)| {
            (
                format!("GPU-{i}"),
                token(json!({ "iss": "nras", "exp": exp, "ueid": "1" })).into(),
            )
        })
        .collect();
    json!([
        ["JWT", token(json!({ "iss": "nras", "exp": overall_exp }))],
        per_gpu
    ])
    .to_string()
}

#[test]
fn the_gpu_verdicts_expiry_is_the_earliest_exp_of_its_tokens() {
    let gpus = json!([{ "evidence": "AA==", "certificate": "AA==" }]);
    let none = json!({});
    // In the key document, where a TD since 2026-10-28 carries it.
    let doc = |answer: String| json!({ "gpu_evidence_list": gpus, "nras_answer": answer, "nras_jwks": "{}" });
    assert_eq!(
        release::nras_expiry(
            &doc(nras_answer(json!(T0 + 3_600), &[json!(T0 + 3_500)])),
            &none
        ),
        Ok(Some(T0 + 3_500))
    );
    assert_eq!(
        release::nras_expiry(
            &doc(nras_answer(
                json!(T0 + 100),
                &[json!(T0 + 3_500), json!(T0 + 200)]
            )),
            &none
        ),
        Ok(Some(T0 + 100))
    );
    // From an older TD, in the collateral its carrier relays: the one `verify_key` reads then.
    let old = json!({ "gpu_evidence_list": gpus });
    let relayed = json!({ "nras_answer": nras_answer(json!(T0 + 50), &[json!(T0 + 60)]) });
    assert_eq!(release::nras_expiry(&old, &relayed), Ok(Some(T0 + 50)));
    // The document's own is the one read when both are there, as `verify_key` does.
    assert_eq!(
        release::nras_expiry(
            &doc(nras_answer(json!(T0 + 70), &[json!(T0 + 80)])),
            &relayed
        ),
        Ok(Some(T0 + 70))
    );
    // A document without GPU evidence carries no verdict (a development node's): no expiry.
    assert_eq!(release::nras_expiry(&none, &relayed), Ok(None));
    assert_eq!(
        release::nras_expiry(&json!({ "gpu_evidence_list": null }), &none),
        Ok(None)
    );
}

#[test]
fn a_gpu_verdict_whose_expiry_does_not_read_is_an_error_not_an_absent_expiry() {
    let doc = |answer: String| {
        json!({ "gpu_evidence_list": [{ "evidence": "AA==", "certificate": "AA==" }],
            "nras_answer": answer })
    };
    let good = token(json!({ "exp": T0 }));
    for answer in [
        String::new(),
        "not json".to_string(),
        json!({}).to_string(),
        json!([["JWT", good], {}]).to_string(),
        json!([["JWT", good]]).to_string(),
        json!([["JWT", "a.b"], { "GPU-0": good }]).to_string(),
        json!([["JWT", "a.!!.c"], { "GPU-0": good }]).to_string(),
        json!([["JWT", good], { "GPU-0": 1 }]).to_string(),
        nras_answer(json!(T0), &[json!("soon")]),
        nras_answer(json!(null), &[json!(T0)]),
        nras_answer(json!(-1), &[json!(T0)]),
        nras_answer(json!(1.5), &[json!(T0)]),
    ] {
        let got = release::nras_expiry(&doc(answer.clone()), &json!({}));
        assert!(got.is_err(), "{answer}: {got:?}");
    }
    // Evidence without any verdict, in the document or the collateral.
    let bare = json!({ "gpu_evidence_list": [{ "evidence": "AA==", "certificate": "AA==" }] });
    assert!(release::nras_expiry(&bare, &json!({})).is_err());
    assert!(release::nras_expiry(&bare, &json!({ "nras_answer": "" })).is_err());
}

/// One token whose `exp` does not read takes nothing from those that did: their earliest is kept,
/// beside what did not read.
#[test]
fn a_gpu_verdict_whose_one_token_does_not_read_keeps_the_exp_of_the_others() {
    let doc = |answer: String| {
        json!({ "gpu_evidence_list": [{ "evidence": "AA==", "certificate": "AA==" }],
            "nras_answer": answer })
    };
    let (exp, unread) = release::nras_expiry_read(
        &doc(nras_answer(
            json!(T0 + 300),
            &[json!("soon"), json!(T0 + 200)],
        )),
        &json!({}),
    );
    assert_eq!(exp, Some(T0 + 200));
    // Named by its rank, never by what it holds.
    assert_eq!(unread, ["the GPU verdict's expiry: token 2"]);
    // Nothing reads: nothing kept, and the part named.
    let (exp, unread) = release::nras_expiry_read(&doc("not json".into()), &json!({}));
    assert_eq!(
        (exp, unread),
        (None, vec!["the GPU verdict's expiry".to_string()])
    );
    // All read; or no GPU evidence at all.
    assert_eq!(
        release::nras_expiry_read(
            &doc(nras_answer(json!(T0 + 9), &[json!(T0 + 8)])),
            &json!({})
        ),
        (Some(T0 + 8), vec![])
    );
    assert_eq!(
        release::nras_expiry_read(&json!({}), &json!({})),
        (None, vec![])
    );
}

// ── The age this proxy allows: a flag, or the pins file ─────────────────────

#[test]
fn the_age_allowed_is_the_flags_then_the_pins_files_then_the_default() {
    assert_eq!(DEFAULT_KEY_MAX_AGE_SECS, 300);
    assert_eq!(MAX_KEY_MAX_AGE_SECS, 86_400);
    assert_eq!(proxy::key_max_age(None, None), Ok(300));
    assert_eq!(proxy::key_max_age(None, Some(120)), Ok(120));
    assert_eq!(proxy::key_max_age(Some("60"), Some(120)), Ok(60));
    assert_eq!(proxy::key_max_age(Some("0"), None), Ok(0));
    assert_eq!(proxy::key_max_age(Some("86400"), None), Ok(86_400));
    for bad in ["86401", "-1", "5m", "", " 60", "1e2"] {
        let e = proxy::key_max_age(Some(bad), None).unwrap_err();
        assert!(e.starts_with("--key-max-age-secs"), "{e}");
    }
    let e = proxy::key_max_age(None, Some(86_401)).unwrap_err();
    assert!(e.starts_with("key_max_age_secs"), "{e}");
}

#[test]
fn the_pins_file_may_name_the_age_allowed() {
    let dir = tempfile::tempdir().unwrap();
    for f in ["r.json", "r.sig", "r.proof"] {
        std::fs::write(dir.path().join(f), "x").unwrap();
    }
    let models = format!(
        "[models.m]\ndigest_hex = \"{}\"\nreference_file = \"r.json\"\n\
         signature_file = \"r.sig\"\ntlog_proof_file = \"r.proof\"\nmachine_type = \"a3-highgpu-1g\"\n",
        "ab".repeat(32)
    );
    let p = dir.path().join("pins.toml");
    std::fs::write(&p, &models).unwrap();
    assert_eq!(proxy::pinned_key_max_age(&p), Ok(None));
    std::fs::write(&p, format!("key_max_age_secs = 120\n\n{models}")).unwrap();
    assert_eq!(proxy::pinned_key_max_age(&p), Ok(Some(120)));
    assert!(proxy::load_pins(&p).is_ok());
    std::fs::write(&p, format!("key_max_age_secs = \"120\"\n\n{models}")).unwrap();
    assert!(proxy::pinned_key_max_age(&p).is_err());
}

#[tokio::test]
async fn the_binary_refuses_an_age_it_does_not_read_before_anything_else() {
    for (value, says) in [("86401", "at most 86400"), ("soon", "a number of seconds")] {
        let child = tokio::process::Command::new(env!("CARGO_BIN_EXE_x0ne-proxy"))
            .args([
                "--gateway",
                "https://gateway.invalid",
                "--key-file",
                "/nonexistent/x0ne.key",
                "--pins",
                "/nonexistent/pins.toml",
                "--key-max-age-secs",
                value,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let out = tokio::time::timeout(Duration::from_secs(20), child.wait_with_output())
            .await
            .expect("x0ne-proxy exits by itself")
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(
            err.contains("--key-max-age-secs") && err.contains(says),
            "{err}"
        );
        assert!(!err.contains("/nonexistent"), "{err}");
    }
}

/// Its module `host_clock` is not at the root of this file: the filter of the runs is
/// `::host_clock::`, a module within another.
mod lead {
    /// The tests of this file held on the host's clock: `ci/proxy-tests.sh` runs them
    /// alone, one at a time, once the others are done (`--alone`); its runs of the
    /// others skip them.
    mod host_clock {
        use super::super::*;

        /// Before, a request found the key past its age and paid the verification on its path:
        /// 1.4 to 2.5 s every 5 minutes. In steady use, the verification is begun ahead, by the first
        /// request in the last fifth of the key's window (60 s at most), and run off every request's
        /// path: no request waits for one after the first, and each key gets one, no more.
        #[tokio::test]
        async fn in_steady_use_the_key_is_verified_ahead_of_its_end_and_no_request_waits_for_it() {
            let (reuse, source) = arc_reuse_at(300);
            // A verification takes 200 ms of real time here.
            source.delay_ms.store(200, Ordering::SeqCst);
            let (first, took, _) = ask_at(&reuse, &source, T0).await;
            let first = first.unwrap();
            assert!(
                !first.reused && took >= Duration::from_millis(200),
                "{took:?}"
            );
            let mut begun_at = Vec::new();
            let mut slowest = Duration::ZERO;
            for t in (10..=1_200).step_by(10) {
                let (lease, took, begun) = ask_at(&reuse, &source, T0 + t).await;
                let lease = lease.unwrap_or_else(|e| panic!("+{t}: {e:?}"));
                assert!(lease.reused, "+{t}");
                assert!(took < Duration::from_millis(100), "+{t}: {took:?}");
                assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok(), "+{t}");
                // The key handed out: the one in use until the one verified ahead is there.
                let want = 1 + (t - 10) / 240;
                assert_eq!(nth(&lease), want, "+{t}");
                slowest = slowest.max(took);
                if begun {
                    begun_at.push(t);
                }
            }
            eprintln!("120 requests over 20 minutes, the slowest waited {slowest:?} for its key");
            assert_eq!(begun_at, [240, 480, 720, 960, 1_200]);
            assert_eq!(source.asked(), 6);
            // An idle proxy verifies nothing: no request, no verification, however long.
            source.clock.store(T0 + 100_000, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert_eq!(source.asked(), 6);
        }

        /// Through the proxy itself: the request in the lead is answered without waiting for the
        /// verification ahead (2 s here), which the proxy runs on a task of its own; the next request is
        /// sealed to the new key. The gateway double refuses every sealed request (503): what counts
        /// here is how long the request waited and which key it was sealed to.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn through_the_proxy_the_request_in_the_lead_does_not_wait_for_the_verification_ahead(
        ) {
            use axum::routing::post;
            let refusal = serde_json::json!({ "error": { "message": "full", "type": "server_error",
                "param": null, "code": "queue_full" } });
            let app = axum::Router::new().route(
                "/v2/e2e/chat",
                post(move || {
                    let refusal = refusal.clone();
                    async move {
                        (
                            axum::http::StatusCode::SERVICE_UNAVAILABLE,
                            axum::Json(refusal),
                        )
                    }
                }),
            );
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let gateway = format!("http://{}", l.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
            let clock = Arc::new(AtomicU64::new(T0));
            let source = Source::new(&clock, FAR, Some(FAR));
            let read = clock.clone();
            let pl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let p = Arc::new(proxy::Proxy {
                gateway: gateway.clone(),
                api_key: "x0ne-sk-k1.secret".into(),
                pins: std::collections::BTreeMap::from([(MODEL.to_string(), "ab".repeat(32))]),
                keys: Box::new(Shared(source.clone())),
                reuse: Reuse::with_clock(300, move || read.load(Ordering::SeqCst)),
                http: reqwest::Client::new(),
                local_token: None,
                bound: pl.local_addr().unwrap(),
                dev: false,
                retries: proxy::RetryGuard::new(true),
            });
            let base = format!("http://{}/v1", pl.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(pl, proxy::router(p)).await.unwrap() });
            let ask = || async {
                let t = std::time::Instant::now();
                let r = reqwest::Client::new()
                    .post(format!("{base}/chat/completions"))
                    .json(&json!({ "model": MODEL, "messages": [{ "role": "user", "content": "q" }] }))
                    .send()
                    .await
                    .unwrap();
                (r.status().as_u16(), t.elapsed())
            };
            assert_eq!(ask().await.0, 503);
            assert_eq!(
                (source.asked(), source.sealed_nth.load(Ordering::SeqCst)),
                (1, 1)
            );
            source.delay_ms.store(2_000, Ordering::SeqCst);
            clock.store(T0 + 250, Ordering::SeqCst);
            let (status, took) = ask().await;
            assert_eq!(status, 503);
            assert!(took < Duration::from_millis(1_000), "{took:?}");
            assert_eq!(source.sealed_nth.load(Ordering::SeqCst), 1);
            // The verification ahead runs on: 2 s. Its key returned, the proxy keeps it within 100 ms
            // (2026-12-05: was 2.5 s from its start, whatever a loaded machine's 2 s took).
            let t = std::time::Instant::now();
            while source.answered.load(Ordering::SeqCst) < 2
                && t.elapsed() < Duration::from_secs(15)
            {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(
                (source.asked(), source.answered.load(Ordering::SeqCst)),
                (2, 2)
            );
            clock.store(T0 + 260, Ordering::SeqCst);
            let (status, took) = ask().await;
            assert_eq!(status, 503);
            assert!(took < Duration::from_millis(1_000), "{took:?}");
            assert_eq!(source.sealed_nth.load(Ordering::SeqCst), 2);
            assert_eq!(source.asked(), 2);
        }
    }
}
