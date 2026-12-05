//! The transparency log's text formats (`tlog`) and the offline check of a
//! logged reference (`transparency::check_offline`): signed notes,
//! checkpoints, `.tlog-proof` files, the witness protocol's request and
//! verifier keys. Whoever serves a reference serves its proof; a log or a
//! witness writes the notes. The keys and the policy are the Go fixtures'
//! (`x0ne-infer/tests/tlog/go/`), as hostile_text_tests.rs reads them.
//!
//! The first byte picks the case:
//! - 0: a signed note, opened under the log's and the witness's keys, its
//!   text read as a checkpoint;
//! - 1: a `.tlog-proof` file, read alone, then checked against Go's logged
//!   reference;
//! - 2: a logged file, checked against Go's intact proof;
//! - 3: a witness request (`old`, a consistency path, a checkpoint);
//! - 4: a verifier key, a decimal, canonical base64;
//! - 5: Go's checkpoint of size 301, up to eight bytes replaced (`edited`),
//!   opened as in case 0;
//! - 6: Go's proof, up to eight bytes replaced, checked as in case 1.
//!
//! Held, beyond "no panic": the checkpoint, edited, opens only while its
//! text is intact; the proof, edited, shows the intact entry or nothing; any
//! proof that verifies shows the policy's origin, an index under its size
//! and the policy's witness; a file that is not the intact one is shown by
//! nothing under the intact proof; a checkpoint, a proof without an `extra`
//! line (`format_tlog_proof` writes none), a witness request and a verifier
//! key read back the same from what they write. The Go log signed other
//! checkpoints with the same key (size 600, `tests/tlog/go/tlog/checkpoint`),
//! and a later checkpoint makes another true proof of the same entry: only
//! the edits of the intact ones are held to them.

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use x0ne_infer::tlog::{self, NoteKey};
use x0ne_infer::transparency::{self, Policy, Tiles};

const GO_VKEYS: &str = include_str!("../../x0ne-infer/tests/tlog/go/vkeys");
const GO_REFERENCE: &[u8] = include_bytes!("../../x0ne-infer/tests/tlog/go/reference-300.json");
const GO_PROOF: &str = include_str!("../../x0ne-infer/tests/tlog/go/reference-300.json.tlog-proof");
const GO_CHECKPOINT: &str = include_str!("../../x0ne-infer/tests/tlog/go/checkpoint-301");
const GO_ORIGIN: &str = "interop.invalid/go-log";
/// 2026-10-23, the day after the Go fixtures were cosigned.
const GO_NOW: u64 = 1_792_750_000;

fn go_key(role: &str) -> NoteKey {
    let line = GO_VKEYS
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{role} ")))
        .expect("a verifier key of that role");
    NoteKey::parse(line).expect("Go's verifier key parses")
}

type Shown = (String, u64, u64, String, Vec<(String, u64)>);

struct Fixed {
    keys: [NoteKey; 2],
    note_text: String,
    policy: Policy,
    control: Shown,
}

fn fixed() -> &'static Fixed {
    static F: OnceLock<Fixed> = OnceLock::new();
    F.get_or_init(|| {
        let policy = Policy {
            origin: GO_ORIGIN.into(),
            log: go_key("log"),
            witnesses: vec![go_key("witness")],
            quorum: 1,
            max_age_s: 100 * 365 * 24 * 3600,
            tiles: Tiles::BesideReference,
        };
        let control = check(&policy, GO_REFERENCE, GO_PROOF).expect("Go's proof shows Go's entry");
        let note = tlog::parse_note(GO_CHECKPOINT).expect("Go's checkpoint is a note");
        Fixed {
            keys: [go_key("log"), go_key("witness")],
            note_text: note.text,
            policy,
            control,
        }
    })
}

/// At most this many bytes of an intact note or proof are replaced: too
/// few to write another signature in place of one.
const MAX_EDITS: usize = 8;

/// `intact` with up to `MAX_EDITS` bytes replaced: each three bytes of
/// `edits` are an offset (two bytes, little-endian, modulo the length) and
/// the byte written there.
fn edited(intact: &[u8], edits: &[u8]) -> Vec<u8> {
    let mut out = intact.to_vec();
    for e in edits.chunks_exact(3).take(MAX_EDITS) {
        let at = usize::from(u16::from_le_bytes([e[0], e[1]])) % out.len();
        out[at] = e[2];
    }
    out
}

fn check(policy: &Policy, reference: &[u8], proof: &str) -> Result<Shown, String> {
    transparency::check_offline(reference, proof, policy, GO_NOW)
        .map(|l| (l.origin, l.index, l.size, l.root_hex, l.cosigned_by))
}

fuzz_target!(|data: &[u8]| {
    let Some((&case, rest)) = data.split_first() else {
        return;
    };
    let f = fixed();
    let text = std::str::from_utf8(rest);
    match case % 7 {
        0 => {
            let Ok(m) = text else { return };
            let Ok(n) = tlog::parse_note(m) else { return };
            let _ = tlog::open_note(&n, &f.keys);
            if let Ok(cp) = tlog::parse_checkpoint(&n.text) {
                assert_eq!(
                    tlog::parse_checkpoint(&cp.text()).as_ref(),
                    Ok(&cp),
                    "a checkpoint does not read back the same"
                );
            }
        }
        1 => {
            let Ok(m) = text else { return };
            if let Ok(p) = tlog::parse_tlog_proof(m) {
                if p.extra.is_none() {
                    let again = tlog::format_tlog_proof(p.index, &p.hashes, &p.checkpoint);
                    assert_eq!(
                        tlog::parse_tlog_proof(&again).as_ref(),
                        Ok(&p),
                        "a proof does not read back the same"
                    );
                }
            }
            if let Ok(v) = check(&f.policy, GO_REFERENCE, m) {
                let witness = &f.keys[1].name;
                assert!(
                    v.0 == GO_ORIGIN
                        && v.1 < v.2
                        && !v.4.is_empty()
                        && v.4.iter().all(|(w, _)| w == witness),
                    "a proof shows another log, an index past its size or another witness: {v:?}"
                );
            }
        }
        2 => {
            let r = check(&f.policy, rest, GO_PROOF);
            assert!(
                r.is_err() || rest == GO_REFERENCE,
                "a changed file is shown by the proof of the intact one"
            );
        }
        3 => {
            let Ok(m) = text else { return };
            if let Ok(a) = tlog::parse_add_checkpoint(m) {
                let again = tlog::format_add_checkpoint(a.old, &a.hashes, &a.checkpoint);
                assert_eq!(
                    tlog::parse_add_checkpoint(&again).as_ref(),
                    Ok(&a),
                    "a witness request does not read back the same"
                );
            }
        }
        5 => {
            let Ok(m) = String::from_utf8(edited(GO_CHECKPOINT.as_bytes(), rest)) else {
                return;
            };
            let Ok(n) = tlog::parse_note(&m) else { return };
            if let Ok(who) = tlog::open_note(&n, &f.keys) {
                assert!(
                    who.is_empty() || n.text == f.note_text,
                    "a signature verifies on a changed text"
                );
            }
        }
        6 => {
            let Ok(m) = String::from_utf8(edited(GO_PROOF.as_bytes(), rest)) else {
                return;
            };
            if let Ok(v) = check(&f.policy, GO_REFERENCE, &m) {
                assert_eq!(v, f.control, "a changed proof shows another entry");
            }
        }
        _ => {
            let Ok(m) = text else { return };
            if let Ok(k) = NoteKey::parse(m) {
                assert_eq!(
                    NoteKey::parse(&k.vkey()).as_ref(),
                    Ok(&k),
                    "a verifier key does not read back the same"
                );
                assert_eq!(k.vkey(), m, "two spellings of one verifier key");
            }
            let _ = tlog::decimal(m);
            let _ = tlog::b64_canonical(m);
        }
    }
});
