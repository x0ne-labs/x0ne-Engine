//! A gateway that serves the TEST log as it pleases, and what a follower takes from it.

use super::*;
use std::collections::BTreeMap;
use std::sync::Mutex;
use x0ne_sdk::attest::TestLog;

const SERVICE: &str = "rehearsal.invalid/service/inference";
const NOW: u64 = 1_800_000_000;
const DAY: u64 = 24 * 3600;

fn at(s: u64) -> Now {
    Now {
        unix: NOW + s,
        mono: Duration::from_secs(1000 + s),
    }
}

/// Document `serial` of `service`: one image, whose reference is `reference <serial>`, and the
/// models `m` and `only-<serial>`.
fn document_of(service: &str, serial: u64) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let hex = |b: &str| crate::hex(&Sha256::digest(b.as_bytes()));
    serde_json::json!({
        "schema": "x0ne-engine/service-pins/v1", "service": service, "serial": serial,
        "images": [{ "version": format!("0.0.{serial}"), "machine_types": ["a3-highgpu-1g"],
            "reference_sha256": hex(&format!("reference {serial}")) }],
        "models": [
            { "name": "m", "digest_hex": weights(serial) },
            { "name": format!("only-{serial}"), "digest_hex": other_weights() },
        ],
    })
    .to_string()
    .into_bytes()
}

/// The digest document `serial` gives model `m`.
fn weights(serial: u64) -> String {
    use sha2::{Digest, Sha256};
    crate::hex(&Sha256::digest(format!("weights {serial}")))
}

fn other_weights() -> String {
    use sha2::{Digest, Sha256};
    crate::hex(&Sha256::digest("other weights"))
}

fn document(serial: u64) -> Vec<u8> {
    document_of(SERVICE, serial)
}

type Answers = BTreeMap<String, Vec<u8>>;

/// Served, it stands for an HTTP 429.
const LATER: &[u8] = b"HTTP 429";

/// What it serves by path, all else an HTTP 404, and what it was asked, with the bound.
#[derive(Clone, Default)]
struct Gateway(Arc<Mutex<(Answers, Vec<(String, usize)>)>>);

impl Served for Gateway {
    fn get<'a>(&'a self, path: &'a str, max: usize) -> Fut<'a, Result<Vec<u8>, NotHad>> {
        Box::pin(async move {
            let mut g = self.0.lock().unwrap();
            g.1.push((path.into(), max));
            match g.0.get(path) {
                Some(bytes) if bytes == LATER => Err(NotHad {
                    why: "the gateway answered HTTP 429".into(),
                    later: true,
                }),
                Some(bytes) => Ok(bytes.clone()),
                None => Err("the gateway answered HTTP 404".into()),
            }
        })
    }
}

impl Gateway {
    fn serves(&self, path: &str, bytes: impl Into<Vec<u8>>) {
        self.0.lock().unwrap().0.insert(path.into(), bytes.into());
    }

    fn drops(&self, path: &str) {
        self.0.lock().unwrap().0.remove(path);
    }

    /// The log as it is, its checkpoint cosigned at `s`.
    fn log(&self, log: &TestLog, s: u64) {
        self.serves("checkpoint", log.checkpoint_note(NOW + s));
        self.serves(
            &format!("tile/entries/000.p/{}", log.size()),
            log.bundles(0).concat(),
        );
    }

    /// Document `serial` and its image's reference, each signed; the document's path.
    fn publishes(&self, serial: u64) -> String {
        let of = [
            (path_of(&document(serial)), document(serial)),
            (reference_path(serial), reference(serial)),
        ];
        for (path, bytes) in &of {
            self.serves(
                &format!("{path}.sig"),
                pins::sign_under_test_keys(bytes, NOW),
            );
            self.serves(path, bytes.clone());
        }
        of.into_iter().next().unwrap().0
    }

    /// The paths asked since the last call.
    fn asked(&self) -> Vec<String> {
        let asked = std::mem::take(&mut self.0.lock().unwrap().1);
        asked.into_iter().map(|(path, _)| path).collect()
    }
}

fn reference(serial: u64) -> Vec<u8> {
    format!("reference {serial}").into_bytes()
}

fn reference_path(serial: u64) -> String {
    use sha2::{Digest, Sha256};
    let sha256 = crate::hex(&Sha256::digest(reference(serial)));
    format!("references/{sha256}.json")
}

fn path_of(document: &[u8]) -> String {
    let named = Latest::of(SERVICE, 1, document);
    format!("service-pins/{}.json", crate::hex(&named.sha256))
}

/// A log of one reference and documents 1 to `n`.
fn logged(n: u64) -> TestLog {
    let mut log = TestLog::new();
    log.append(b"a reference");
    for serial in 1..=n {
        log.append_entry(Latest::of(SERVICE, serial, &document(serial)).entry());
    }
    log
}

/// A gateway that serves the log of documents 1 to `n`, and each of them.
fn serving(n: u64) -> Gateway {
    let g = Gateway::default();
    g.log(&logged(n), 0);
    for serial in 1..=n {
        g.publishes(serial);
    }
    g
}

fn follow(g: &Gateway, file: Option<&Path>) -> Follow {
    Follow::open(g.clone(), SERVICE, file.map(Path::to_path_buf)).unwrap()
}

/// The number of the document accepted, or why none is.
async fn seen(f: &Follow, now: Now) -> Result<u64, Stopped> {
    f.look(now).await.accepted.map(|a| a.document.serial())
}

fn withheld(r: Result<u64, Stopped>) -> String {
    match r {
        Err(Stopped::Withheld(why)) => why,
        other => panic!("not withheld: {other:?}"),
    }
}

/// The log, then the document it names last and its signature, each within its bound. A log
/// that did not grow is one question; one that grew, its new entries and the new document.
#[tokio::test]
async fn a_look_asks_for_what_it_lacks_and_nothing_else() {
    let g = serving(2);
    let f = follow(&g, None);
    assert_eq!(seen(&f, at(0)).await, Ok(2));
    let two = path_of(&document(2));
    let asked = std::mem::take(&mut g.0.lock().unwrap().1);
    let expected = [
        ("checkpoint".to_string(), 64 << 10),
        ("tile/entries/000.p/3".into(), 256 * 1026),
        (two.clone(), 64 << 10),
        (format!("{two}.sig"), 4096),
        (reference_path(2), 1 << 20),
        (format!("{}.sig", reference_path(2)), 4096),
    ];
    assert_eq!(asked, expected);
    assert_eq!(seen(&f, at(60)).await, Ok(2));
    assert_eq!(g.asked(), ["checkpoint"]);
    g.log(&logged(3), 120);
    let three = g.publishes(3);
    assert_eq!(seen(&f, at(120)).await, Ok(3));
    let of = reference_path(3);
    let (sig, of_sig) = (format!("{three}.sig"), format!("{of}.sig"));
    let expected = [
        "checkpoint",
        "tile/entries/000.p/4",
        &three,
        &sig,
        &of,
        &of_sig,
    ];
    assert_eq!(g.asked(), expected);
}

/// SECURITY: an image that the last document leaves out is accepted no more from the first look
/// that reads it.
#[tokio::test]
async fn an_image_is_withdrawn_by_the_document_that_leaves_it_out() {
    let g = serving(1);
    let f = follow(&g, None);
    let accepts = |look: Look, reference: &str| {
        let document = &look.accepted.unwrap().document;
        let image = document.image(reference.as_bytes(), "a3-highgpu-1g", NOW);
        image.is_ok()
    };
    assert!(accepts(f.look(at(0)).await, "reference 1"));
    g.log(&logged(2), 1);
    g.publishes(2);
    assert!(!accepts(f.look(at(1)).await, "reference 1"));
    assert!(accepts(f.look(at(2)).await, "reference 2"));
}

/// SECURITY: a gateway that shows a later document in the log and holds it back stops the
/// proxy: at once, at every look after, when the log then goes silent, and after a restart. It
/// goes on when the document comes.
#[tokio::test]
async fn a_document_held_back_stops_the_proxy_across_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("state");
    let g = serving(1);
    let f = follow(&g, Some(&file));
    assert_eq!(seen(&f, at(0)).await, Ok(1));
    g.log(&logged(2), 1);
    for s in 1..4 {
        assert!(withheld(seen(&f, at(s)).await).contains("404"));
    }
    let restarted = follow(&g, Some(&file));
    assert!(withheld(seen(&restarted, at(4)).await).contains("404"));
    let note = logged(2).checkpoint_note(NOW + 5);
    g.drops("checkpoint");
    for f in [&f, &restarted, &follow(&g, Some(&file))] {
        assert!(matches!(seen(f, at(5)).await, Err(Stopped::Unread(_))));
    }
    // The log of before is no way back either.
    g.log(&logged(1), 5);
    for f in [&f, &restarted, &follow(&g, Some(&file))] {
        let e = seen(f, at(5)).await.unwrap_err();
        assert!(e.to_string().contains("log-rollback"), "{e}");
    }
    g.serves("checkpoint", note);
    g.publishes(2);
    for f in [&f, &restarted, &follow(&g, Some(&file))] {
        assert_eq!(seen(f, at(6)).await, Ok(2));
    }
}

/// SECURITY: what is served for the document is taken only as the log and x0ne signed it.
#[tokio::test]
async fn a_document_that_is_not_the_one_named_and_signed_is_withheld() {
    let g = serving(2);
    let f = follow(&g, None);
    let two = path_of(&document(2));
    let sig = format!("{two}.sig");
    let signature = |of: &[u8]| pins::sign_under_test_keys(of, NOW);
    for (path, bytes, why) in [
        (&two, document(1), "not the bytes the log names"),
        (&sig, signature(&document(1)), "signature"),
        (&sig, vec![], "signature"),
    ] {
        g.serves(path, bytes);
        let e = withheld(seen(&f, at(0)).await);
        assert!(e.contains(why), "{e}");
        g.publishes(2);
    }
    g.drops(&sig);
    assert!(withheld(seen(&f, at(0)).await).contains("404"));
    g.publishes(2);
    assert_eq!(seen(&f, at(0)).await, Ok(2));
}

/// SECURITY: a gateway that says nothing new, by silence or by the same old checkpoint, is
/// followed three days from that checkpoint's cosignatures, to the second, and said meanwhile.
#[tokio::test]
async fn a_gateway_that_says_nothing_new_is_followed_three_days_and_no_more() {
    let g = serving(1);
    let (silent, frozen) = (follow(&g, None), follow(&g, None));
    for f in [&silent, &frozen] {
        assert_eq!(seen(f, at(0)).await, Ok(1));
    }
    let end = pins::MAX_AGE_S;
    assert_eq!(end, 3 * DAY);
    assert_eq!(seen(&frozen, at(end)).await, Ok(1));
    let e = seen(&frozen, at(end + 1)).await.unwrap_err();
    assert!(e.to_string().contains("log-checkpoint"), "{e}");
    g.drops("checkpoint");
    let look = silent.look(at(end)).await;
    assert_eq!(look.accepted.unwrap().document.serial(), 1);
    assert_eq!(look.said.len(), 1, "{:?}", look.said);
    assert!(look.said[0].contains("404"), "{:?}", look.said);
    assert!(matches!(
        seen(&silent, at(end + 1)).await,
        Err(Stopped::Unread(_))
    ));
}

/// SECURITY: this machine's clock set back after a reading does not make it last longer.
#[tokio::test]
async fn a_clock_set_back_does_not_make_a_document_last() {
    let g = serving(1);
    let f = follow(&g, None);
    let accepted = f.look(at(0)).await.accepted.unwrap();
    let now = |unix: u64, mono: u64| Now {
        unix: NOW + unix,
        mono: at(mono).mono,
    };
    let end = pins::MAX_AGE_S;
    assert!(accepted.holds_at(now(0, end)));
    assert!(!accepted.holds_at(now(0, end + 1)));
    assert!(!accepted.holds_at(now(end + 1, 0)));
    g.drops("checkpoint");
    assert_eq!(seen(&f, now(0, end)).await, Ok(1));
    assert!(matches!(
        seen(&f, now(0, end + 1)).await,
        Err(Stopped::Unread(_))
    ));
}

/// SECURITY: two proxies on one file. What one read, the other goes on from: it lets its older
/// document go though the log is silent to it, and never writes the file back.
#[tokio::test]
async fn two_proxies_on_one_file_never_take_it_back() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("state");
    let g = serving(1);
    let (a, b) = (follow(&g, Some(&file)), follow(&g, Some(&file)));
    for f in [&a, &b] {
        assert_eq!(seen(f, at(0)).await, Ok(1));
    }
    let slow = kept_in(&file, SERVICE).unwrap().unwrap();
    g.log(&logged(2), 1);
    g.publishes(2);
    assert_eq!(seen(&a, at(1)).await, Ok(2));
    let kept = std::fs::read(&file).unwrap();
    b.keep(&slow).unwrap();
    assert_eq!(std::fs::read(&file).unwrap(), kept);
    g.drops("checkpoint");
    assert!(matches!(seen(&b, at(2)).await, Err(Stopped::Unread(_))));
    assert_eq!(seen(&a, at(2)).await, Ok(2));
    assert_eq!(std::fs::read(&file).unwrap(), kept);
}

/// SECURITY: a file that is there and does not read as this service's state is an error, never
/// a first launch; so is one that cannot be written, before any document is taken.
#[tokio::test]
async fn a_state_that_does_not_read_or_cannot_be_kept_stops_the_proxy() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("state");
    let g = serving(1);
    let open = |service: &str| Follow::open(g.clone(), service, Some(file.clone())).map(drop);
    assert_eq!(open(SERVICE), Ok(()));
    let f = follow(&g, Some(&file));
    assert_eq!(seen(&f, at(0)).await, Ok(1));
    assert_eq!(open(SERVICE), Ok(()));
    let good = std::fs::read_to_string(&file).unwrap();
    let e = open("rehearsal.invalid/service/other").unwrap_err();
    assert!(e.contains("not a state for"), "{e}");
    for bad in [
        "",
        "x",
        &good[..good.len() - 1],
        &good.replace("serial 1", "serial 2 "),
    ] {
        std::fs::write(&file, bad).unwrap();
        assert!(open(SERVICE).is_err(), "{bad:?}");
        assert!(matches!(seen(&f, at(1)).await, Err(Stopped::Unkept(_))));
    }
    std::fs::remove_file(&file).unwrap();
    let f = follow(&g, Some(&dir.path().join("no directory").join("state")));
    g.asked();
    assert!(matches!(seen(&f, at(0)).await, Err(Stopped::Unkept(_))));
    assert_eq!(g.asked(), ["checkpoint", "tile/entries/000.p/2"]);
}

/// A log that names no document for the service accepts nothing, another service's or an entry
/// out of turn included, which is said.
#[tokio::test]
async fn a_log_that_names_no_document_for_the_service_accepts_nothing() {
    let g = Gateway::default();
    let mut log = logged(0);
    let other = "rehearsal.invalid/service/other";
    log.append_entry(Latest::of(other, 1, &document_of(other, 1)).entry());
    log.append_entry(Latest::of(SERVICE, 2, &document(2)).entry());
    g.log(&log, 0);
    g.publishes(2);
    let f = follow(&g, None);
    let look = f.look(at(0)).await;
    assert_eq!(look.accepted.unwrap_err(), Stopped::Unnamed);
    assert_eq!(look.said, ["entry 2: names document 2 after document 0"]);
    assert_eq!(seen(&f, at(1)).await, Err(Stopped::Unnamed));
}

/// SECURITY: a proxy of another process that keeps its state in the same file has its turn first:
/// what it wrote is read before anything is written, and while it holds the turn nothing is.
#[tokio::test]
async fn a_state_is_kept_in_turn_with_another_process() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("state");
    let g = serving(2);
    let f = follow(&g, Some(&file));
    // Another process's lock is another open file's, in this process too (flock(2)).
    let other = std::fs::File::create(dir.path().join("state.lock")).unwrap();
    other.lock().unwrap();
    let stopped = seen(&f, at(0)).await;
    assert!(
        matches!(&stopped, Err(Stopped::Unkept(why)) if why.contains("held")),
        "{stopped:?}"
    );
    assert!(!file.exists());
    other.unlock().unwrap();
    assert_eq!(seen(&f, at(1)).await, Ok(2));
    assert!(file.exists());
}

/// Two images in one document, each with its reference: `reference <n>` for each of `serials`.
fn overlapping(serial: u64, images: &[(u64, Option<u64>)]) -> Vec<u8> {
    let mut document: serde_json::Value = serde_json::from_slice(&document(serial)).unwrap();
    let image = |&(n, until): &(u64, Option<u64>)| {
        let mut image = serde_json::json!({ "version": format!("0.0.{n}"),
            "machine_types": ["a3-highgpu-1g"],
            "reference_sha256": &reference_path(n)["references/".len()..][..64] });
        if let Some(until) = until {
            image["accepted_until_unix"] = until.into();
        }
        image
    };
    document["images"] = images.iter().map(image).collect();
    document.to_string().into_bytes()
}

fn versions(accepted: &Accepted, now: u64) -> Vec<String> {
    versions_at(accepted, at(now - NOW))
}

fn versions_at(accepted: &Accepted, now: Now) -> Vec<String> {
    let of = |(image, _): (&pins::Image, &Reference)| image.version.clone();
    accepted.images(now).map(of).collect()
}

/// A gateway whose log names one document, `document`, which it serves signed.
fn serving_one(document: &[u8]) -> Gateway {
    let g = Gateway::default();
    let mut log = logged(0);
    log.append_entry(Latest::of(SERVICE, 1, document).entry());
    g.log(&log, 0);
    let path = path_of(document);
    g.serves(
        &format!("{path}.sig"),
        pins::sign_under_test_keys(document, NOW),
    );
    g.serves(&path, document);
    g
}

/// SECURITY: what is served for a reference is taken only as the bytes the document names, and
/// not the reference of another image of the same list. An image without its reference is left
/// out alone, said, and asked for again at the next look; the others stay.
#[tokio::test]
async fn an_image_whose_reference_is_not_the_one_named_is_left_out_alone() {
    let g = serving_one(&overlapping(1, &[(1, None), (2, None)]));
    g.publishes(1);
    let two = reference_path(2);
    let f = follow(&g, None);
    for (served, why) in [
        (None, "404"),
        (Some(reference(1)), "not the bytes the document names"),
        (
            Some(b"reference 2 ".to_vec()),
            "not the bytes the document names",
        ),
    ] {
        g.serves(&format!("{two}.sig"), "a signature");
        match served {
            Some(bytes) => g.serves(&two, bytes),
            None => g.drops(&two),
        }
        let look = f.look(at(0)).await;
        assert_eq!(versions(&look.accepted.unwrap(), NOW), ["0.0.1"]);
        assert_eq!(look.said.len(), 1, "{:?}", look.said);
        assert!(
            look.said[0].contains("0.0.2") && look.said[0].contains(why),
            "{:?}",
            look.said
        );
    }
    g.publishes(2);
    g.asked();
    let look = f.look(at(1)).await;
    assert_eq!(versions(&look.accepted.unwrap(), NOW), ["0.0.1", "0.0.2"]);
    assert!(look.said.is_empty(), "{:?}", look.said);
    // The one held is not asked for again.
    assert_eq!(g.asked(), ["checkpoint", &two, &format!("{two}.sig")]);
}

/// SECURITY: a document of which no image's reference comes accepts nothing.
#[tokio::test]
async fn a_document_without_any_reference_accepts_nothing() {
    let g = serving(1);
    g.drops(&reference_path(1));
    let f = follow(&g, None);
    assert!(withheld(seen(&f, at(0)).await).contains("0.0.1"));
    g.publishes(1);
    assert_eq!(seen(&f, at(1)).await, Ok(1));
}

/// SECURITY: an image on its way out is accepted to its last second and not after, in a
/// document still held.
#[tokio::test]
async fn an_image_on_its_way_out_goes_at_its_second() {
    let g = serving_one(&overlapping(1, &[(2, None), (1, Some(NOW + 600))]));
    g.publishes(1);
    g.publishes(2);
    let accepted = follow(&g, None).look(at(0)).await.accepted.unwrap();
    assert_eq!(versions(&accepted, NOW + 600), ["0.0.2", "0.0.1"]);
    assert_eq!(versions(&accepted, NOW + 601), ["0.0.2"]);
}

/// The clocks the test sets: seconds since [`NOW`], on the wall and on the monotonic one.
#[derive(Clone, Default)]
struct Clock(Arc<Mutex<(u64, u64)>>);

impl Clock {
    fn set(&self, s: u64) {
        *self.0.lock().unwrap() = (s, s);
    }

    /// The machine sleeps `s` seconds: the monotonic clock does not count them.
    fn sleeps(&self, s: u64) {
        self.0.lock().unwrap().0 += s;
    }

    fn now(&self) -> Now {
        let (wall, mono) = *self.0.lock().unwrap();
        Now {
            unix: at(wall).unix,
            mono: at(mono).mono,
        }
    }
}

fn watch(g: &Gateway, clock: &Clock) -> Arc<Watch> {
    let clock = clock.clone();
    Arc::new(Watch::new(follow(g, None), move || clock.now()))
}

fn serial(w: &Watch) -> Result<u64, Stopped> {
    w.accepted().map(|a| a.document.serial())
}

/// SECURITY: what is accepted is asked at each question, not when the log was last read: a
/// document past its last second is accepted no more though no look came to say so.
#[tokio::test]
async fn a_document_past_its_end_is_accepted_no_more_without_a_look() {
    let (g, clock) = (serving(1), Clock::default());
    let w = watch(&g, &clock);
    assert!(matches!(w.accepted(), Err(Stopped::Unread(_))));
    w.look().await;
    clock.set(pins::MAX_AGE_S);
    assert_eq!(serial(&w), Ok(1));
    clock.set(pins::MAX_AGE_S + 1);
    assert!(matches!(w.accepted(), Err(Stopped::Unread(_))));
}

/// The log is read again once a day, and ahead of the end of what is held when that comes
/// sooner; after a look that gave nothing new, within the minute it may be asked again.
#[tokio::test]
async fn the_log_is_read_again_each_day_and_ahead_of_the_end() {
    let (g, clock) = (serving(1), Clock::default());
    let w = watch(&g, &clock);
    assert_eq!(w.next_look(), Duration::ZERO);
    w.look().await;
    assert_eq!(w.next_look(), Duration::from_secs(DAY));
    clock.set(DAY - 10);
    assert_eq!(w.next_look(), Duration::from_secs(10));
    // The same checkpoint, two and a half days old: half a day is left.
    let late = 2 * DAY + DAY / 2;
    clock.set(late);
    w.look().await;
    assert_eq!(w.next_look(), Duration::from_secs(DAY / 4));
    g.drops("checkpoint");
    w.look().await;
    assert_eq!(serial(&w), Ok(1));
    assert_eq!(w.next_look(), Duration::from_secs(60));
}

/// SECURITY: a node whose image is not accepted has the log read again, once a minute at most
/// however many questions meet it, and says whether anything else is accepted since.
#[tokio::test]
async fn an_image_not_accepted_has_the_log_read_again_once_a_minute() {
    let (g, clock) = (serving(1), Clock::default());
    let w = watch(&g, &clock);
    w.look().await;
    g.asked();
    let read = |g: &Gateway| g.asked().iter().filter(|p| *p == "checkpoint").count();
    for _ in 0..3 {
        assert!(!w.look_again().await);
    }
    assert_eq!(read(&g), 0, "read less than a minute ago");
    clock.set(60);
    for _ in 0..3 {
        assert!(!w.look_again().await);
    }
    assert_eq!(read(&g), 1);
    g.log(&logged(2), 120);
    g.publishes(2);
    clock.set(120);
    let (a, b) = tokio::join!(w.look_again(), w.look_again());
    assert!(a || b);
    assert_eq!(read(&g), 1, "two at once read it once");
    assert_eq!(serial(&w), Ok(2));
}

/// A machine that slept: its monotonic clock did not count that time, the wall clock did. The
/// log is due, and a question may have it read at once.
#[tokio::test]
async fn a_machine_that_slept_reads_the_log_again() {
    let (g, clock) = (serving(1), Clock::default());
    let w = watch(&g, &clock);
    w.look().await;
    g.asked();
    clock.sleeps(DAY);
    assert_eq!(w.next_look(), Duration::ZERO);
    assert!(!w.look_again().await);
    assert_eq!(g.asked(), ["checkpoint"]);
}

/// Waits for what a task of the proxy's does, 5,000 looks a millisecond apart at most.
async fn until(what: &str, done: impl Fn() -> bool) {
    for _ in 0..5_000 {
        if done() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    panic!("not in time: {what}");
}

/// The log is read as it comes due, without a question, for as long as somebody watches it.
#[tokio::test]
async fn the_log_is_read_as_it_comes_due_without_a_question() {
    let (g, clock) = (serving(1), Clock::default());
    let w = watch(&g, &clock);
    w.look().await;
    w.keep_reading(Duration::from_millis(1));
    g.log(&logged(2), DAY);
    g.publishes(2);
    clock.set(DAY);
    until("the second document is read", || serial(&w) == Ok(2)).await;
    let left = Arc::downgrade(&w);
    drop(w);
    until("the task ends", || left.strong_count() == 0).await;
}

/// A look that a question had made between two turns of the task, and that read nothing, is made
/// again a minute later, not at the task's turn after that minute.
#[tokio::test(start_paused = true)]
async fn a_look_that_read_nothing_is_made_again_a_minute_after_it() {
    let g = serving(1);
    let started = tokio::time::Instant::now();
    let clock = move || Now {
        unix: NOW + started.elapsed().as_secs(),
        mono: started.elapsed(),
    };
    let w = Arc::new(Watch::new(follow(&g, None), clock));
    w.look().await;
    w.keep_reading(LOOK_AGAIN);
    tokio::time::sleep(Duration::from_secs(63)).await;
    g.drops("checkpoint");
    assert!(!w.look_again().await);
    assert_eq!(g.asked().last().unwrap(), "checkpoint");
    tokio::time::sleep(Duration::from_secs(59)).await;
    assert_eq!(g.asked(), [""; 0], "less than a minute after");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(g.asked(), ["checkpoint"]);
}

/// Has `w` look five times at a gateway that says to come back later: each wait is drawn.
async fn told_later(w: &Arc<Watch>) {
    let mut waits = std::collections::BTreeSet::new();
    for _ in 0..5 {
        w.look().await;
        waits.insert(w.next_look());
    }
    let (first, last) = (waits.first().unwrap(), waits.last().unwrap());
    let from = Duration::from_secs(60);
    assert!(*first >= from && *last < from + from / 2, "{waits:?}");
    assert!(waits.len() > 1, "not drawn: {waits:?}");
}

/// SECURITY: a gateway that says to come back later has nothing accepted in the document's place,
/// and the one before is relied on no more. It is asked again after a minute and up to a half
/// more, drawn each time, whatever it said so for.
#[tokio::test]
async fn a_gateway_that_says_to_come_back_later_is_asked_again_apart() {
    let (g, clock) = (serving(1), Clock::default());
    let w = watch(&g, &clock);
    let document = path_of(&document(1));
    for path in ["checkpoint", &document, &reference_path(1)] {
        let had = g.0.lock().unwrap().0[path].clone();
        g.serves(path, LATER);
        told_later(&w).await;
        let why = w.accepted().unwrap_err();
        let unread = path == "checkpoint";
        assert_eq!(matches!(why, Stopped::Unread(_)), unread, "{why}");
        assert_eq!(matches!(why, Stopped::Later(_)), !unread, "{why}");
        assert!(why.to_string().contains("HTTP 429"), "{why}");
        g.serves(path, had);
    }
    w.look().await;
    assert_eq!(serial(&w), Ok(1));
    assert_eq!(w.next_look(), Duration::from_secs(DAY));
    // The log is not read: the document stays until its end.
    let had = g.0.lock().unwrap().0["checkpoint"].clone();
    g.serves("checkpoint", LATER);
    told_later(&w).await;
    assert_eq!(serial(&w), Ok(1));
    g.serves("checkpoint", had);
    // The log names a later one, which does not come: neither is accepted.
    g.log(&logged(2), 0);
    let second = g.publishes(2);
    g.serves(&second, LATER);
    told_later(&w).await;
    assert!(matches!(w.accepted(), Err(Stopped::Later(_))));
}

/// An image whose reference is to come later is left out, the others are accepted, and it is
/// asked for again without a question.
#[tokio::test]
async fn a_reference_to_come_later_is_not_left_for_a_day() {
    let clock = Clock::default();
    let g = serving_one(&overlapping(1, &[(1, None), (2, None)]));
    g.publishes(2);
    g.serves(&reference_path(1), LATER);
    let w = watch(&g, &clock);
    w.look().await;
    assert_eq!(versions(&w.accepted().unwrap(), NOW), ["0.0.2"]);
    assert!(w.next_look() < Duration::from_secs(90));
    g.drops(&reference_path(1));
    w.look().await;
    assert_eq!(versions(&w.accepted().unwrap(), NOW), ["0.0.2"]);
    assert_eq!(w.next_look(), Duration::from_secs(DAY));
}

/// What a look has to say is said once, however often the next ones say it again.
#[tokio::test]
async fn what_a_look_says_is_said_when_it_changes() {
    let (g, clock) = (serving(1), Clock::default());
    let w = watch(&g, &clock);
    let read = w.look_in_turn().await;
    let (m, only) = (weights(1), other_weights());
    let model = |name: &str, digest: &str| format!("model {name}: sha256 {}", &digest[..16]);
    let first = "document 1 is followed: image 0.0.1; models: 2".to_string();
    assert_eq!(read, [first, model("m", &m), model("only-1", &only)]);
    assert_eq!(w.look_in_turn().await, [""; 0]);
    g.drops("checkpoint");
    let silent = w.look_in_turn().await;
    assert!(silent[0].contains("was not read"), "{silent:?}");
    assert_eq!(w.look_in_turn().await, [""; 0]);
    clock.set(pins::MAX_AGE_S + 1);
    let stopped = w.look_in_turn().await;
    assert!(stopped[0].starts_with("nothing is accepted, no question is sent: "));
}

#[path = "follow_proxy_tests.rs"]
mod through_a_proxy;

/// A digest that changes under a model's name is said, however many models there are, and the
/// digests that did not are not said again.
#[tokio::test]
async fn a_digest_that_changes_is_said_among_many_models() {
    let of = |serial: u64, last: &str| {
        let mut d: serde_json::Value =
            serde_json::from_slice(&overlapping(serial, &[(1, None)])).unwrap();
        let digest = |i: u64| if i == 39 { last } else { "11" }.repeat(32);
        let models = (0..40).map(
            |i| serde_json::json!({ "name": format!("model-{i}:120b"), "digest_hex": digest(i) }),
        );
        d["models"] = models.collect();
        d.to_string().into_bytes()
    };
    let (one, two) = (of(1, "22"), of(2, "33"));
    let (g, clock) = (serving_one(&one), Clock::default());
    g.publishes(1);
    let w = watch(&g, &clock);
    let line = |digits: &str| format!("model model-39:120b: sha256 {}", digits.repeat(8));
    let said = w.look_in_turn().await;
    assert_eq!((said.len(), said.last()), (41, Some(&line("22"))));
    let mut log = TestLog::new();
    log.append(b"a reference");
    for (serial, document) in [(1, &one), (2, &two)] {
        log.append_entry(Latest::of(SERVICE, serial, document).entry());
    }
    g.log(&log, 60);
    let path = path_of(&two);
    let signature = pins::sign_under_test_keys(&two, NOW);
    g.serves(&format!("{path}.sig"), signature);
    g.serves(&path, two);
    clock.set(60);
    let first = "document 2 is followed: image 0.0.1; models: 40".to_string();
    assert_eq!(w.look_in_turn().await, [first, line("33")]);
}

/// The same gateway, slow: what is below the path set is answered once none is.
#[derive(Clone)]
struct Slow(Gateway, Arc<Mutex<Option<&'static str>>>);

impl Slow {
    fn of(g: &Gateway) -> Self {
        Slow(g.clone(), Arc::default())
    }

    fn holds(&self, below: Option<&'static str>) {
        *self.1.lock().unwrap() = below;
    }

    fn watch(&self, clock: &Clock) -> Arc<Watch> {
        let (follow, clock) = (Follow::open(self.clone(), SERVICE, None), clock.clone());
        Arc::new(Watch::new(follow.unwrap(), move || clock.now()))
    }
}

impl Served for Slow {
    fn get<'a>(&'a self, path: &'a str, max: usize) -> Fut<'a, Result<Vec<u8>, NotHad>> {
        Box::pin(async move {
            let held = || self.1.lock().unwrap().is_some_and(|p| path.starts_with(p));
            while held() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            self.0.get(path, max).await
        })
    }
}

/// SECURITY: who asked for a look may leave before its end. The document that the log no longer
/// names last is relied on no more, the look goes on until the later one is there, and the log is
/// read no more than once in that minute.
#[tokio::test]
async fn a_look_goes_on_when_who_asked_for_it_leaves() {
    let (g, clock) = (serving(1), Clock::default());
    let slow = Slow::of(&g);
    let w = slow.watch(&clock);
    w.look().await;
    assert_eq!(serial(&w), Ok(1));
    g.log(&logged(2), 60);
    g.publishes(2);
    slow.holds(Some("service-pins/"));
    clock.set(60);
    g.asked();
    for _ in 0..5 {
        let left = tokio::time::timeout(Duration::from_millis(20), w.look_again()).await;
        assert!(left.is_err(), "the look ended without document 2");
        let why = w.accepted().map(|a| a.document.serial()).unwrap_err();
        assert!(why.to_string().contains("not had yet"), "{why}");
    }
    slow.holds(None);
    until("document 2", || serial(&w) == Ok(2)).await;
    let read = g.asked().iter().filter(|p| *p == "checkpoint").count();
    assert_eq!(read, 1, "the log was read again within the minute");
    assert_eq!(w.next_look(), Duration::from_secs(DAY));
}

/// A reference whose signature was served wrong once is left out, then asked for again.
#[tokio::test]
async fn a_signature_served_wrong_once_does_not_last() {
    let g = serving_one(&overlapping(1, &[(1, None), (2, None)]));
    g.publishes(1);
    g.publishes(2);
    let path = format!("{}.sig", reference_path(1));
    for wrong in [vec![], pins::sign_under_test_keys(&reference(2), NOW)] {
        let f = follow(&g, None);
        g.serves(&path, wrong);
        let look = f.look(at(0)).await;
        assert_eq!(versions(&look.accepted.unwrap(), NOW), ["0.0.2"]);
        assert!(look.said[0].contains("0.0.1"), "{:?}", look.said);
        assert!(look.said[0].contains("signature"), "{:?}", look.said);
        g.publishes(1);
        let look = f.look(at(60)).await;
        assert_eq!(versions(&look.accepted.unwrap(), NOW), ["0.0.1", "0.0.2"]);
    }
}

/// SECURITY: this machine's clock set back after a reading does not bring back an image past its
/// last second.
#[tokio::test]
async fn a_clock_set_back_does_not_bring_an_image_back() {
    let g = serving_one(&overlapping(1, &[(2, None), (1, Some(NOW + 600))]));
    g.publishes(1);
    g.publishes(2);
    let clock = Clock::default();
    let w = watch(&g, &clock);
    w.look().await;
    clock.set(600);
    assert_eq!(
        versions_at(&w.accepted().unwrap(), w.now()),
        ["0.0.2", "0.0.1"]
    );
    *clock.0.lock().unwrap() = (0, 601);
    assert_eq!(versions_at(&w.accepted().unwrap(), w.now()), ["0.0.2"]);
}

/// A document that accepts no image is said as what it is, not as one that did not come.
#[tokio::test]
async fn a_document_that_withdraws_every_image_is_said_as_such() {
    let g = serving_one(&overlapping(1, &[]));
    let look = follow(&g, None).look(at(0)).await;
    assert_eq!(
        look.accepted.unwrap_err().to_string(),
        "x0ne's last signed document accepts no image for this service"
    );
}

/// SECURITY: two proxies on one file, each shown another log of the same length at once: the
/// second to keep what it read finds the other's there, and stops.
#[tokio::test]
async fn another_log_of_the_same_length_in_the_file_stops_the_proxy() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("state");
    let g = serving(1);
    let f = follow(&g, Some(&file));
    assert_eq!(seen(&f, at(0)).await, Ok(1));
    let state = f.held.lock().await.state.clone();
    assert_eq!(f.keep(&state), Ok(()));
    let mut other = TestLog::new();
    other.append(b"another reference");
    other.append_entry(Latest::of(SERVICE, 1, &document(1)).entry());
    g.log(&other, 0);
    let alone = follow(&g, None);
    assert_eq!(seen(&alone, at(0)).await, Ok(1));
    let state = alone.held.lock().await.state.clone();
    let e = f.keep(&state).unwrap_err();
    assert!(e.contains("another log"), "{e}");
}
