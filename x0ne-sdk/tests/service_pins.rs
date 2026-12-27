//! `pins`: a client follows the images and models a service may answer with, on the TEST log and
//! under the TEST archive key: from nothing, then from the text it kept. What it is refused, it
//! is told at a step named for it, with the relay's code: 100 for the log, 99 for the document.

use x0ne_sdk::attest::{self, LogMemory, Refusal, SignedReference, TestLog};
use x0ne_sdk::pins::{self, Latest, Reading, State};

const REFERENCE: &[u8] =
    include_bytes!("../../x0ne-infer/tests/run_fixtures/x0ne-cvm-0.2.3-rtmr0-pinned.json");
const SERVICE: &str = "rehearsal.invalid/service/inference";
const NOW: u64 = 1_800_000_000;

/// Document `serial`, which accepts the reference's image, and its signature.
fn document(serial: u64) -> (Vec<u8>, Vec<u8>) {
    let reference = "c47957dd3c951781c78c70a529e86cde21c09fbfe417391c76d9115b8747dc1d";
    let digest = "3d675142eb550fc787556e9c129489bfe0372c4c5786e228b747cc2c817dc2f1";
    let text = format!(
        r#"{{"schema":"x0ne-engine/service-pins/v1","service":"{SERVICE}","serial":{serial},"images":[{{"version":"0.2.3","reference_sha256":"{reference}","machine_types":["a3-highgpu-1g"]}}],"models":[{{"name":"gpt-oss:20b","digest_hex":"{digest}"}}]}}"#
    );
    let signature = pins::sign_under_test_keys(text.as_bytes(), NOW);
    (text.into_bytes(), signature)
}

fn advance(state: &State, log: &TestLog) -> Result<Reading, Refusal> {
    let bundles = log.bundles(state.size());
    pins::advance_under_test_keys(state, &log.checkpoint_note(NOW), &bundles, NOW)
}

fn logged(documents: u64) -> TestLog {
    let mut log = TestLog::new();
    log.append(REFERENCE);
    for serial in 1..=documents {
        log.append_entry(Latest::of(SERVICE, serial, &document(serial).0).entry());
    }
    log
}

#[test]
fn a_client_follows_the_documents_from_the_text_it_kept() {
    let mut kept = State::first(SERVICE).to_text();
    for serial in 1..=3 {
        let log = logged(serial);
        let state = State::from_text(SERVICE, &kept).unwrap();
        // What it asks for, by name: the bundles that hold what it has not read.
        let asked = pins::to_ask_under_test_keys(&state, &log.checkpoint_note(NOW), NOW).unwrap();
        assert_eq!(asked, [format!("tile/entries/000.p/{}", serial + 1)]);
        let read = advance(&state, &log).unwrap();
        let latest = read.state.latest().unwrap();
        assert_eq!(latest.serial, serial);
        let (text, signature) = document(serial);
        let taken = pins::read_under_test_keys(&text, &signature, latest, NOW).unwrap();
        assert!(taken.image(REFERENCE, "a3-highgpu-1g", NOW).is_ok());
        assert!(taken.image(REFERENCE, "a3-highgpu-8g", NOW).is_err());
        assert!(taken.image(b"another", "a3-highgpu-1g", NOW).is_err());
        assert!(taken.model("gpt-oss:20b").is_some());
        assert_eq!(taken.model("gpt-oss:120b"), None);
        kept = read.state.to_text();
    }
}

/// SECURITY: the document before is refused as soon as the log names a later one, whoever still
/// serves it, and so is one that another key signs.
#[test]
fn the_document_before_is_refused_once_a_later_one_is_named() {
    let state = advance(&State::first(SERVICE), &logged(2)).unwrap().state;
    let latest = state.latest().unwrap();
    let read = |(text, signature): (Vec<u8>, Vec<u8>)| {
        pins::read_under_test_keys(&text, &signature, latest, NOW)
    };
    assert!(read(document(2)).is_ok());
    for (given, why) in [
        (document(1), "not the bytes the log names"),
        ((document(2).0, document(1).1), "signature"),
        ((document(2).0, vec![]), "signature"),
    ] {
        let e = read(given).unwrap_err();
        assert_eq!((e.step, e.code), ("service-pins", 99), "{e}");
        assert!(e.reason.contains(why), "{e}");
    }
}

/// SECURITY: a log that went back, was rewritten, is too old or is not served whole gives no
/// reading, at a step that says which.
#[test]
fn a_log_that_does_not_follow_the_one_read_is_refused_at_its_step() {
    let state = advance(&State::first(SERVICE), &logged(2)).unwrap().state;
    let refused = |r: Result<Reading, Refusal>, step: &str| {
        let e = r.expect_err(step);
        assert_eq!((e.step, e.code), (step, 100), "{e}");
    };
    refused(advance(&state, &logged(1)), "log-rollback");
    let mut other = TestLog::new();
    for serial in 1..=4 {
        other.append(&[serial]);
    }
    refused(advance(&state, &other), "log-root");
    let grown = logged(3);
    let old = grown.checkpoint_note(NOW - pins::MAX_AGE_S - 1);
    let bundles = grown.bundles(state.size());
    let given = |note: &str, bundles| pins::advance_under_test_keys(&state, note, bundles, NOW);
    refused(given(&old, &bundles), "log-checkpoint");
    refused(given(&grown.checkpoint_note(NOW), &[]), "log-entries");
    assert!(given(&grown.checkpoint_note(NOW), &bundles).is_ok());
}

/// The example of the format, for whoever writes another client: two documents, their
/// signatures and the log that names them, as a service serves them, under the TEST keys and
/// read at [`NOW`]. The second lets the first one's image go ten minutes later.
const EXAMPLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/service_pins_example");
const NEXT_REFERENCE: &[u8] =
    include_bytes!("../../x0ne-infer/tests/reference/x0ne-cvm-0.2.4.json");

const FIRST: &str = r#"{
  "schema": "x0ne-engine/service-pins/v1",
  "service": "rehearsal.invalid/service/inference",
  "serial": 1,
  "images": [
    {
      "version": "0.2.3",
      "reference_sha256": "c47957dd3c951781c78c70a529e86cde21c09fbfe417391c76d9115b8747dc1d",
      "machine_types": ["a3-highgpu-1g"]
    }
  ],
  "models": [
    {
      "name": "gpt-oss:20b",
      "digest_hex": "3d675142eb550fc787556e9c129489bfe0372c4c5786e228b747cc2c817dc2f1"
    }
  ]
}
"#;
const SECOND: &str = r#"{
  "schema": "x0ne-engine/service-pins/v1",
  "service": "rehearsal.invalid/service/inference",
  "serial": 2,
  "images": [
    {
      "version": "0.2.4",
      "reference_sha256": "7c8c401966ff58c1ef34fa544543122a701b00e040009cad3afe248f0a2557c9",
      "machine_types": ["a3-highgpu-1g"]
    },
    {
      "version": "0.2.3",
      "reference_sha256": "c47957dd3c951781c78c70a529e86cde21c09fbfe417391c76d9115b8747dc1d",
      "machine_types": ["a3-highgpu-1g"],
      "accepted_until_unix": 1800000600
    }
  ],
  "models": [
    {
      "name": "gpt-oss:20b",
      "digest_hex": "3d675142eb550fc787556e9c129489bfe0372c4c5786e228b747cc2c817dc2f1"
    }
  ]
}
"#;

/// Reference, document, reference, document: both types of entry in one log.
fn example_log() -> TestLog {
    let mut log = TestLog::new();
    log.append(REFERENCE);
    log.append_entry(Latest::of(SERVICE, 1, FIRST.as_bytes()).entry());
    log.append(NEXT_REFERENCE);
    log.append_entry(Latest::of(SERVICE, 2, SECOND.as_bytes()).entry());
    log
}

fn example_files() -> Vec<(&'static str, Vec<u8>)> {
    let log = example_log();
    let sign = |text: &str| pins::sign_under_test_keys(text.as_bytes(), NOW);
    vec![
        ("service-pins-1.json", FIRST.into()),
        ("service-pins-1.json.sig", sign(FIRST)),
        ("service-pins-2.json", SECOND.into()),
        ("service-pins-2.json.sig", sign(SECOND)),
        ("checkpoint", log.checkpoint_note(NOW).into()),
        ("tile/entries/000.p/4", log.bundles(0).remove(0)),
        (
            "state",
            advance(&State::first(SERVICE), &log)
                .unwrap()
                .state
                .to_text()
                .into(),
        ),
    ]
}

/// The files of the example are what this crate signs and serves today, to the byte: a change
/// of the format shows here. `X0NE_WRITE_EXAMPLE=<directory>` writes them there instead.
#[test]
fn the_example_files_are_the_format() {
    for (name, bytes) in example_files() {
        if let Some(to) = std::env::var_os("X0NE_WRITE_EXAMPLE") {
            let path = std::path::Path::new(&to).join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
            continue;
        }
        let held = std::fs::read(std::path::Path::new(EXAMPLE).join(name));
        assert!(held.unwrap_or_default() == bytes, "{name}");
    }
}

#[test]
fn the_example_reads_as_a_client_reads_a_service() {
    let served = |name: &str| std::fs::read(std::path::Path::new(EXAMPLE).join(name)).unwrap();
    let checkpoint = String::from_utf8(served("checkpoint")).unwrap();
    let asked = pins::to_ask_under_test_keys(&State::first(SERVICE), &checkpoint, NOW).unwrap();
    let bundles: Vec<_> = asked.iter().map(|path| served(path)).collect();
    let read =
        pins::advance_under_test_keys(&State::first(SERVICE), &checkpoint, &bundles, NOW).unwrap();
    assert_eq!(read.state.to_text().into_bytes(), served("state"));
    assert_eq!(read.passed_over, [""; 0]);
    let latest = read.state.latest().unwrap();
    let (text, signature) = (
        served("service-pins-2.json"),
        served("service-pins-2.json.sig"),
    );
    let taken = pins::read_under_test_keys(&text, &signature, latest, NOW).unwrap();
    let on = |reference, now| taken.image(reference, "a3-highgpu-1g", now).is_ok();
    assert!(on(NEXT_REFERENCE, NOW) && on(REFERENCE, NOW + 600) && !on(REFERENCE, NOW + 601));
    assert!(on(NEXT_REFERENCE, NOW + 601));
}

/// What pins a reference today reads a log that names documents too: the entries of the other
/// type are leaves like any other to its proof and to its memory.
#[test]
fn a_reference_is_admitted_from_a_log_that_names_documents_too() {
    let (signature, _) = attest::sign_reference_under_test_keys(REFERENCE, NOW);
    let mut memory = LogMemory::new();
    let mut before = TestLog::new();
    before.append(REFERENCE);
    for (log, consistency) in [
        (before, None),
        (example_log(), Some(example_log().consistency(1, NOW))),
    ] {
        let signed = SignedReference {
            json: REFERENCE,
            signature: &signature,
            tlog_proof: &log.proof(0, NOW),
        };
        attest::admit_reference_under_test_keys(&signed, &mut memory, consistency.as_deref(), NOW)
            .unwrap();
    }
}

/// SECURITY: bytes are signed by the archive key, whole, or refused by the signature's own step
/// and code.
#[test]
fn bytes_the_archive_key_did_not_sign_are_refused() {
    let signed = |bytes: &[u8], signature: &[u8]| {
        x0ne_sdk::pins::signed_under_test_keys(bytes, signature, NOW).map_err(|r| (r.step, r.code))
    };
    let signature = x0ne_sdk::pins::sign_under_test_keys(b"a reference", NOW);
    assert_eq!(signed(b"a reference", &signature), Ok(()));
    let other = x0ne_sdk::pins::sign_under_test_keys(b"another", NOW);
    for (bytes, signature) in [
        (&b"a referencf"[..], &signature[..]),
        (b"a reference", &other),
        (b"a reference", &signature[..signature.len() - 1]),
        (b"a reference", b""),
    ] {
        assert_eq!(signed(bytes, signature), Err(("signature", 99)));
    }
}
