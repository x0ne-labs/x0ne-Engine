//! The history's own checks: what `whole` and `so_far` take as a history
//! with nothing missing, and every way a history can be cut that they
//! refuse. The tests of the step thread read every history through them.

use super::*;

fn launch(seq: u64, step: u64) -> Entry {
    Entry::Launch(Record {
        seq,
        step,
        lanes: vec![LaneLine {
            lane: 0,
            request: seq,
            key: "alone:0".into(),
            op: Op::Held,
        }],
    })
}

/// The checks of invariant 0: a history is whole when its records are
/// numbered from 0 with no gap and its one stop line, last, counts one more
/// launch than the last number; no launch is a stop line of 0 and nothing
/// else. A failure is a cut history (a record lost at its start, in its
/// middle or at its end, a stop line lost or doubled) taken as whole.
#[test]
fn a_cut_history_is_never_taken_as_whole() {
    let stop = |launches| Entry::Stop { launches };
    assert_eq!(whole(&[stop(0)]), Ok(Vec::new()));
    let three = [launch(0, 0), launch(1, 0), launch(2, 1), stop(3)];
    let records = whole(&three).expect("whole");
    assert_eq!(records.iter().map(|r| r.seq).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(so_far(&three[..3]).expect("so far").len(), 3);
    for (what, cut) in [
        ("empty", vec![]),
        ("no stop line", vec![launch(0, 0), launch(1, 0)]),
        (
            "the first record lost",
            vec![launch(1, 0), launch(2, 1), stop(3)],
        ),
        ("a record lost", vec![launch(0, 0), launch(2, 1), stop(3)]),
        ("the last records lost", vec![launch(0, 0), stop(3)]),
        (
            "a launch not recorded",
            vec![launch(0, 0), launch(1, 0), stop(3)],
        ),
        ("a stop of 0 after records", vec![launch(0, 0), stop(0)]),
        ("a record twice", vec![launch(0, 0), launch(0, 0), stop(1)]),
        ("two stop lines", vec![launch(0, 0), stop(1), stop(1)]),
        (
            "a record after the stop",
            vec![launch(0, 0), stop(1), launch(1, 0)],
        ),
        ("a stop line, then no launch", vec![stop(1)]),
    ] {
        assert!(whole(&cut).is_err(), "{what}: taken as whole");
    }
    // While the thread runs: no stop line yet, numbered from 0.
    assert_eq!(so_far(&[]), Ok(Vec::new()));
    assert!(so_far(&[launch(1, 0)]).is_err(), "the first record lost");
    assert!(so_far(&[launch(0, 0), launch(2, 0)]).is_err(), "a gap");
    assert!(so_far(&[launch(0, 0), stop(1)]).is_err(), "stopped already");
}

/// A record and the stop line are one JSON line each, in the file's own
/// words: the op by name, the key as text. A failure is a line another
/// process cannot read back as what was recorded.
#[test]
fn a_line_reads_back_as_what_was_recorded() {
    let record = Entry::Launch(Record {
        seq: 4,
        step: 2,
        lanes: vec![
            LaneLine {
                lane: 0,
                request: 7,
                key: "sealed:ab".into(),
                op: Op::Decode,
            },
            LaneLine {
                lane: 3,
                request: 9,
                key: "sealed:ab".into(),
                op: Op::Prefill,
            },
        ],
    });
    let line = serde_json::to_string(&record).unwrap();
    assert!(!line.contains('\n'));
    assert_eq!(
        line,
        r#"{"launch":{"seq":4,"step":2,"lanes":[{"lane":0,"request":7,"key":"sealed:ab","op":"decode"},{"lane":3,"request":9,"key":"sealed:ab","op":"prefill"}]}}"#
    );
    assert_eq!(serde_json::from_str::<Entry>(&line).unwrap(), record);
    let stop = Entry::Stop { launches: 5 };
    assert_eq!(
        serde_json::to_string(&stop).unwrap(),
        r#"{"stop":{"launches":5}}"#
    );
    for op in [Op::Open, Op::Prefill, Op::Decode, Op::Release, Op::Held] {
        let text = serde_json::to_string(&op).unwrap();
        assert_eq!(serde_json::from_str::<Op>(&text).unwrap(), op, "{text}");
    }
    use crate::backend::BatchKey;
    assert_eq!(key_text(&BatchKey::Alone(12)), "alone:12");
    assert_eq!(
        key_text(&BatchKey::Client([0xab; 32])),
        format!("client:{}", "ab".repeat(32))
    );
    assert_eq!(
        key_text(&BatchKey::Sealed([0x0c; 32])),
        format!("sealed:{}", "0c".repeat(32))
    );
}
