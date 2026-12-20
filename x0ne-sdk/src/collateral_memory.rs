//! The caller's memory of Intel's collateral, against its rollback.
//!
//! Intel signs what it publishes, not that it is still the latest: a TCB
//! info, a QE identity or a CRL that Intel has since replaced still
//! verifies. A carrier may relay one within the age limit
//! ([`crate::attest::Policy::max_collateral_age_secs`], a day) or, for the
//! root CA's CRL, whose age is not judged, until its nextUpdate (a year).
//! The relay fetches from Intel itself; a caller that reads the collateral
//! through a carrier needs a defence of its own, and this is it. It opens no
//! socket: a client that fetched from Intel would tell Intel when and where
//! x0ne is used, and a page cannot fetch from Intel at all.
//!
//! The model is The Update Framework's rollback protection (TUF
//! specification 1.0.37, section 5.4.3 and 5.5.5: a client refuses metadata
//! whose version is lower than the version it already trusts, and keeps what
//! it trusts, sections 5.3.8 and 5.4.5), and this crate's memory of the log
//! ([`crate::attest::LogMemory`]). Remembered, for every document a key was
//! verified on:
//!
//! - a TCB info, per FMSPC and per channel (`early`, `standard`): the highest
//!   `tcbEvaluationDataNumber` and the latest `issueDate`;
//! - a QE identity, per channel: the same;
//! - a PCK CRL, per issuing CA (`platform`, `processor`), and the root CA's
//!   CRL: the highest `cRLNumber` and the latest `thisUpdate`.
//!
//! A document older than the memory on any of these is a rollback: refused
//! under `strict` (76, at `tcb` or `revocation`), named under `transparent`
//! ([`crate::attest::VerifiedKey::collateral_rollback`]). A memory starts at
//! [`FLOOR`], compiled into each release from Intel's documents in the
//! repository's fixtures, as TUF ships a trusted root with the client
//! (section 5.2): a client that never saw a newer document still refuses one
//! older than its release.
//!
//! A CRL without a cRLNumber is never taken as newer for want of one: where
//! the memory or the floor holds a number under its name it is a rollback,
//! and where neither does it is held to its thisUpdate. A memory holds at
//! most [`MAX_ENTRIES`] documents: a key whose documents a full memory
//! cannot all keep is refused (76, at `collateral-memory`), under both
//! modes, so no key is accepted on a document the memory then forgets.
//!
//! What it does not prove: that a document is Intel's latest. A client that
//! has not seen the newer document, and whose release predates it, takes the
//! older one. The memory is the caller's to keep: this crate writes no file
//! ([`CollateralMemory::to_json`], [`CollateralMemory::from_json`]); a memory
//! lost or emptied starts over at the floor, and whoever can write it can put
//! an older one back. PCK CRLs carry cRLNumber 1 whatever their date
//! (measured on Intel's CRLs of 2026-10-18 and 2026-10-22): their memory
//! rests on thisUpdate.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The version of [`CollateralMemory::to_json`]. A reader refuses another.
pub const SCHEMA: &str = "x0ne-sdk/collateral-memory/v1";

/// The largest memory [`CollateralMemory::from_json`] reads.
pub const MAX_BYTES: usize = 64 * 1024;

/// The most documents a memory holds. One FMSPC takes two TCB info entries.
/// A memory that is full raises the documents it holds and takes no new
/// name: a key verified on a document it cannot keep is refused (76, at
/// `collateral-memory`), never accepted and forgotten. The caller then
/// clears the memory, which starts over at the floor, or keeps one memory
/// per service.
pub const MAX_ENTRIES: usize = 256;

/// What this release takes as the oldest Intel may serve: the highest
/// numbers of Intel's documents in the repository's fixtures when it was
/// built (`x0ne-infer/tests/pcs_live/`). The test
/// `x0ne-sdk/tests/collateral_floor.rs` fails when a fixture carries a higher
/// number, so the floor's numbers move with each release. It holds no date:
/// a document is held to the dates the caller's memory saw, not the floor's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Floor {
    /// `tcbEvaluationDataNumber` of the TCB info and QE identity on Intel's
    /// `early` channel (`tests/pcs_live/2026-10-28/`, `2026-10-22/`).
    pub early_evaluation: u64,
    /// The same on the `standard` channel.
    pub standard_evaluation: u64,
    /// `cRLNumber` of Intel's root CA CRL (`tests/pcs_live/2026-10-23/`).
    pub root_crl_number: u64,
}

/// This release's floor.
pub const FLOOR: Floor = Floor {
    early_evaluation: 22,
    standard_evaluation: 20,
    root_crl_number: 1,
};

/// What the memory keeps of one document: the highest number and the latest
/// date of the documents seen under its name.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seen {
    /// `tcbEvaluationDataNumber` (TCB info, QE identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<u64>,
    /// `cRLNumber`, big-endian hex without leading zero bytes (CRLs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crl_number_hex: Option<String>,
    /// `issueDate` (TCB info, QE identity), `thisUpdate` (CRLs).
    pub issued_unix: u64,
}

/// One verified document, as the memory compares and keeps it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Document {
    /// Its name in the memory: `tcb_info/<channel>/<fmspc>`,
    /// `qe_identity/<channel>`, `pck_crl/<ca>`, `root_crl`.
    pub(crate) key: String,
    /// How a refusal names it.
    pub(crate) what: String,
    pub(crate) evaluation: Option<u64>,
    /// `cRLNumber`, big-endian, no leading zero byte.
    pub(crate) crl_number: Option<Vec<u8>>,
    pub(crate) issued_unix: u64,
}

impl Document {
    /// A TCB info of `channel` for `fmspc_hex`.
    pub(crate) fn tcb_info(channel: &str, fmspc_hex: &str, evaluation: u64, issued: u64) -> Self {
        let fmspc = fmspc_hex.to_ascii_lowercase();
        Self {
            key: format!("tcb_info/{channel}/{fmspc}"),
            what: format!("Intel's {channel} TCB info for FMSPC {fmspc}"),
            evaluation: Some(evaluation),
            crl_number: None,
            issued_unix: issued,
        }
    }

    /// A QE identity of `channel`.
    pub(crate) fn qe_identity(channel: &str, evaluation: u64, issued: u64) -> Self {
        Self {
            key: format!("qe_identity/{channel}"),
            what: format!("Intel's {channel} QE identity"),
            evaluation: Some(evaluation),
            crl_number: None,
            issued_unix: issued,
        }
    }

    /// The CRL of the PCK CA `ca` (`platform`, `processor`).
    pub(crate) fn pck_crl(ca: &str, number: Option<Vec<u8>>, this_update: u64) -> Self {
        Self {
            key: format!("pck_crl/{ca}"),
            what: format!("Intel's PCK {ca} CA CRL"),
            evaluation: None,
            crl_number: number,
            issued_unix: this_update,
        }
    }

    /// The root CA's CRL.
    pub(crate) fn root_crl(number: Option<Vec<u8>>, this_update: u64) -> Self {
        Self {
            key: "root_crl".into(),
            what: "Intel's root CA CRL".into(),
            evaluation: None,
            crl_number: number,
            issued_unix: this_update,
        }
    }
}

/// Big-endian magnitude without leading zero bytes.
fn trimmed(be: &[u8]) -> &[u8] {
    let start = be.iter().position(|b| *b != 0).unwrap_or(be.len());
    &be[start..]
}

/// `a < b` for two big-endian magnitudes.
fn below(a: &[u8], b: &[u8]) -> bool {
    let (a, b) = (trimmed(a), trimmed(b));
    (a.len(), a) < (b.len(), b)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) || s.len() > 64 {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// The newest the caller has seen of each of Intel's documents, kept by the
/// caller between calls and between runs ([`Self::to_json`],
/// [`Self::from_json`]). Empty: what this release's [`FLOOR`] alone says.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CollateralMemory {
    seen: BTreeMap<String, Seen>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    schema: String,
    seen: BTreeMap<String, Seen>,
}

impl CollateralMemory {
    /// Nothing seen yet: a caller's first verification, held to the floor.
    pub fn new() -> Self {
        Self::default()
    }

    /// What to keep, as JSON: `{"schema": SCHEMA, "seen": {<name>: Seen}}`.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(Wire {
            schema: SCHEMA.into(),
            seen: self.seen.clone(),
        })
        .unwrap_or(serde_json::Value::Null)
    }

    /// A memory kept from an earlier verification: [`SCHEMA`], at most
    /// [`MAX_BYTES`] and [`MAX_ENTRIES`], every name one this crate writes,
    /// every entry what its name's document carries (a TCB info and a QE
    /// identity their evaluation and no cRLNumber, a CRL no evaluation), a
    /// cRLNumber written as this crate writes it. Anything else is refused:
    /// a memory that cannot be read is the caller's to clear, never silently
    /// dropped nor read as one that holds less.
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        let len = serde_json::to_vec(v).map(|b| b.len()).unwrap_or(usize::MAX);
        if len > MAX_BYTES {
            return Err(format!(
                "collateral memory: {len} bytes, at most {MAX_BYTES}"
            ));
        }
        let w: Wire =
            serde_json::from_value(v.clone()).map_err(|e| format!("collateral memory: {e}"))?;
        if w.schema != SCHEMA {
            return Err(format!(
                "collateral memory: schema {:?}, expected {SCHEMA:?}",
                w.schema
            ));
        }
        if w.seen.len() > MAX_ENTRIES {
            return Err(format!(
                "collateral memory: {} documents, at most {MAX_ENTRIES}",
                w.seen.len()
            ));
        }
        for (key, seen) in &w.seen {
            let kind = kind_of(key)
                .ok_or_else(|| format!("collateral memory: {key:?} names no document"))?;
            let odd = match (kind, seen.evaluation, &seen.crl_number_hex) {
                (Kind::Evaluated, None, _) => {
                    Some("no evaluation, which a TCB info and a QE identity carry")
                }
                (Kind::Evaluated, _, Some(_)) => Some("a cRLNumber, which only a CRL carries"),
                (Kind::Crl, Some(_), _) => Some("an evaluation, which a CRL does not carry"),
                _ => None,
            };
            if let Some(odd) = odd {
                return Err(format!("collateral memory: {key}: {odd}"));
            }
            if let Some(n) = &seen.crl_number_hex {
                let bytes = unhex(n).ok_or_else(|| {
                    format!("collateral memory: {key}: cRLNumber {n:?} is not hex")
                })?;
                if hex(trimmed(&bytes)) != *n {
                    return Err(format!(
                        "collateral memory: {key}: cRLNumber {n:?} is not as this crate writes it \
                         (lowercase hex, no leading zero byte)"
                    ));
                }
            }
        }
        Ok(Self { seen: w.seen })
    }

    /// What the memory and the floor say of the document named `key`: the
    /// higher number and the later date of the two.
    fn newest(&self, key: &str) -> Seen {
        let floor = floor_of(key);
        let Some(kept) = self.seen.get(key) else {
            return floor;
        };
        let crl_number_hex = match (&kept.crl_number_hex, &floor.crl_number_hex) {
            (Some(k), Some(f)) => {
                let (kb, fb) = (unhex(k).unwrap_or_default(), unhex(f).unwrap_or_default());
                Some(if below(&kb, &fb) {
                    f.clone()
                } else {
                    k.clone()
                })
            }
            (k, f) => k.clone().or_else(|| f.clone()),
        };
        Seen {
            evaluation: kept.evaluation.max(floor.evaluation),
            crl_number_hex,
            issued_unix: kept.issued_unix.max(floor.issued_unix),
        }
    }

    /// Why `doc` is older than the newest seen, or `None` when it is not.
    pub(crate) fn rollback(&self, doc: &Document) -> Option<String> {
        let seen = self.newest(&doc.key);
        let mut why = Vec::new();
        if let (Some(have), Some(want)) = (doc.evaluation, seen.evaluation) {
            if have < want {
                why.push(format!("TCB evaluation {have}, below {want}"));
            }
        }
        if let Some(want) = &seen.crl_number_hex {
            let want_b = unhex(want).unwrap_or_default();
            let show = |b: &[u8]| match trimmed(b) {
                [] => "00".to_string(),
                t => hex(t),
            };
            match &doc.crl_number {
                Some(have) if below(have, &want_b) => {
                    why.push(format!("cRLNumber {}, below {}", show(have), show(&want_b)));
                }
                Some(_) => {}
                // No number to compare where one is known: not taken as
                // newer for want of it, whatever its date.
                None => why.push(format!("no cRLNumber, {} known", show(&want_b))),
            }
        }
        if doc.issued_unix < seen.issued_unix {
            why.push(format!(
                "issued at {}, before {} already seen",
                doc.issued_unix, seen.issued_unix
            ));
        }
        (!why.is_empty()).then(|| {
            format!(
                "{} is older than the newest this client has seen or this release \
                 knows ({}): a rollback",
                doc.what,
                why.join(", ")
            )
        })
    }

    /// Keep every one of `documents`, the ones a key was just verified on:
    /// the higher number and the later date of each and of what was kept
    /// under its name. All or nothing: when the names among them that the
    /// memory does not hold yet would take it past [`MAX_ENTRIES`], nothing
    /// is kept and the error says the memory is full, which refuses the key
    /// (76, at `collateral-memory`).
    pub(crate) fn keep(&mut self, documents: &[Document]) -> Result<(), String> {
        let mut new: Vec<&str> = documents
            .iter()
            .map(|d| d.key.as_str())
            .filter(|key| !self.seen.contains_key(*key))
            .collect();
        new.sort_unstable();
        new.dedup();
        if self.seen.len().saturating_add(new.len()) > MAX_ENTRIES {
            return Err(format!(
                "collateral memory: full ({} documents kept of at most {MAX_ENTRIES}, {} more \
                 for this key): a key is not accepted on documents the memory cannot keep; \
                 clear the memory, or keep one per service",
                self.seen.len(),
                new.len()
            ));
        }
        for d in documents {
            self.remember(d);
        }
        Ok(())
    }

    /// Keep `doc`: the higher number and the later date of it and of what
    /// was kept. [`Self::keep`] holds the cap before it adds a name.
    fn remember(&mut self, doc: &Document) {
        let kept = self.seen.entry(doc.key.clone()).or_default();
        kept.evaluation = kept.evaluation.max(doc.evaluation);
        if let Some(n) = &doc.crl_number {
            let higher = match kept.crl_number_hex.as_deref().and_then(unhex) {
                Some(k) => below(&k, n),
                None => true,
            };
            if higher {
                kept.crl_number_hex = Some(hex(trimmed(n)));
            }
        }
        kept.issued_unix = kept.issued_unix.max(doc.issued_unix);
    }
}

/// What a name's document carries: an evaluation (a TCB info, a QE
/// identity) or a cRLNumber when it has one (a CRL).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Evaluated,
    Crl,
}

/// The kind of the document `key` names; `None` for a name [`Document`]
/// does not write.
fn kind_of(key: &str) -> Option<Kind> {
    let channel = |c: &str| c == "early" || c == "standard";
    match key.split('/').collect::<Vec<_>>().as_slice() {
        ["tcb_info", c, fmspc] => (channel(c)
            && fmspc.len() == 12
            && fmspc
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
        .then_some(Kind::Evaluated),
        ["qe_identity", c] => channel(c).then_some(Kind::Evaluated),
        ["pck_crl", ca] => (*ca == "platform" || *ca == "processor").then_some(Kind::Crl),
        ["root_crl"] => Some(Kind::Crl),
        _ => None,
    }
}

/// What [`FLOOR`] says of the document named `key`.
fn floor_of(key: &str) -> Seen {
    let evaluation = if key.starts_with("tcb_info/early/") || key == "qe_identity/early" {
        Some(FLOOR.early_evaluation)
    } else if key.starts_with("tcb_info/standard/") || key == "qe_identity/standard" {
        Some(FLOOR.standard_evaluation)
    } else {
        None
    };
    let crl_number_hex =
        (key == "root_crl").then(|| hex(trimmed(&FLOOR.root_crl_number.to_be_bytes())));
    Seen {
        evaluation,
        crl_number_hex,
        issued_unix: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crl(n: u64, at: u64) -> Document {
        Document::root_crl(Some(trimmed(&n.to_be_bytes()).to_vec()), at)
    }

    /// The memory refuses each document older than the newest kept under
    /// its name, on its number or on its date, and keeps the newest of both.
    #[test]
    fn a_document_older_than_the_newest_seen_is_a_rollback() {
        let mut m = CollateralMemory::new();
        let t = 1_800_000_000;
        let early = |e, at| Document::tcb_info("early", "00806F050000", e, at);
        assert_eq!(m.rollback(&early(22, t)), None);
        m.remember(&early(23, t));
        let why = m.rollback(&early(22, t + 10)).unwrap();
        assert!(why.contains("TCB evaluation 22, below 23"), "{why}");
        assert!(why.contains("FMSPC 00806f050000"), "{why}");
        let why = m.rollback(&early(23, t - 1)).unwrap();
        assert!(why.contains(&format!("issued at {}", t - 1)), "{why}");
        assert_eq!(m.rollback(&early(23, t)), None);
        // Another FMSPC, another channel: their own names.
        assert_eq!(
            m.rollback(&Document::tcb_info("early", "00906ed50000", 22, t - 9)),
            None
        );
        assert_eq!(
            m.rollback(&Document::tcb_info("standard", "00806f050000", 20, t - 9)),
            None
        );
        m.remember(&crl(2, t));
        assert!(m
            .rollback(&crl(1, t + 5))
            .unwrap()
            .contains("cRLNumber 01, below 02"));
        assert!(m.rollback(&crl(2, t - 1)).is_some());
        assert_eq!(m.rollback(&crl(3, t)), None);
        // Remembering an older one keeps the newest of each.
        m.remember(&early(22, t + 50));
        assert_eq!(
            m.newest("tcb_info/early/00806f050000"),
            Seen {
                evaluation: Some(23),
                crl_number_hex: None,
                issued_unix: t + 50
            }
        );
    }

    /// A fresh memory is this release's floor: an evaluation or a root CRL
    /// number below it is a rollback, and a kept value below it does not
    /// lower it.
    #[test]
    fn a_fresh_memory_holds_each_document_to_the_release_floor() {
        let mut m = CollateralMemory::new();
        let below_early =
            Document::tcb_info("early", "00806f050000", FLOOR.early_evaluation - 1, 1);
        assert!(m.rollback(&below_early).is_some());
        let below_std = Document::qe_identity("standard", FLOOR.standard_evaluation - 1, 1);
        assert!(m.rollback(&below_std).is_some());
        assert!(m.rollback(&crl(FLOOR.root_crl_number - 1, 1)).is_some());
        assert_eq!(m.rollback(&crl(FLOOR.root_crl_number, 1)), None);
        // A root CRL without a number cannot be held to the floor's: it is
        // not taken as newer for want of one.
        let why = m.rollback(&Document::root_crl(None, 1)).unwrap();
        assert!(why.contains("no cRLNumber, 01 known"), "{why}");
        m.seen.insert(
            "qe_identity/early".into(),
            Seen {
                evaluation: Some(1),
                crl_number_hex: None,
                issued_unix: 0,
            },
        );
        assert!(m
            .rollback(&Document::qe_identity(
                "early",
                FLOOR.early_evaluation - 1,
                5
            ))
            .is_some());
    }

    /// What is kept reads back the same; a memory of another schema, over
    /// its caps, naming another document or carrying a number that is not
    /// hex is refused, not dropped.
    #[test]
    fn the_memory_round_trips_and_refuses_what_it_cannot_read() {
        let mut m = CollateralMemory::new();
        m.remember(&Document::tcb_info("early", "00806f050000", 23, 7));
        m.remember(&Document::pck_crl("platform", Some(vec![1]), 9));
        m.remember(&crl(1, 3));
        let kept = m.to_json();
        assert_eq!(kept["schema"], SCHEMA);
        assert_eq!(CollateralMemory::from_json(&kept).unwrap(), m);
        let mut other = kept.clone();
        other["schema"] = "x0ne-sdk/collateral-memory/v2".into();
        assert!(CollateralMemory::from_json(&other)
            .unwrap_err()
            .contains("v2"));
        let mut unknown = kept.clone();
        unknown["seen"]["tcb_info/late/00806f050000"] = serde_json::json!({"issued_unix": 1});
        assert!(CollateralMemory::from_json(&unknown)
            .unwrap_err()
            .contains("names no document"));
        let mut odd = kept.clone();
        odd["seen"]["root_crl"]["crl_number_hex"] = "0x1".into();
        assert!(CollateralMemory::from_json(&odd)
            .unwrap_err()
            .contains("not hex"));
        let mut extra = kept;
        extra["note"] = "x".into();
        assert!(CollateralMemory::from_json(&extra).is_err());
        let many: BTreeMap<String, Seen> = (0..=MAX_ENTRIES)
            .map(|i| {
                (
                    format!("tcb_info/early/{i:012x}"),
                    Seen {
                        evaluation: Some(22),
                        ..Seen::default()
                    },
                )
            })
            .collect();
        let big = serde_json::json!({"schema": SCHEMA, "seen": many});
        assert!(CollateralMemory::from_json(&big).is_err());
        let huge = serde_json::json!({"schema": "x".repeat(MAX_BYTES)});
        assert!(CollateralMemory::from_json(&huge)
            .unwrap_err()
            .contains("at most"));
    }

    /// SECURITY: a CRL without a cRLNumber is never taken as
    /// newer for want of one. Where the memory or the floor holds a number
    /// under its name, it is a rollback; where neither does (a PCK CRL never
    /// numbered), it is held to its thisUpdate.
    #[test]
    fn a_crl_without_a_number_is_not_taken_where_one_is_known() {
        let mut m = CollateralMemory::new();
        let t = 1_800_000_000;
        // Never numbered: its date alone, both ways.
        assert_eq!(m.rollback(&Document::pck_crl("platform", None, t)), None);
        m.seen.insert(
            "pck_crl/platform".into(),
            Seen {
                evaluation: None,
                crl_number_hex: None,
                issued_unix: t,
            },
        );
        assert_eq!(m.rollback(&Document::pck_crl("platform", None, t)), None);
        assert!(m
            .rollback(&Document::pck_crl("platform", None, t - 1))
            .unwrap()
            .contains("issued at"));
        // Numbered once: one without a number is refused, whatever its date.
        m.seen.insert(
            "pck_crl/platform".into(),
            Seen {
                evaluation: None,
                crl_number_hex: Some("07".into()),
                issued_unix: t,
            },
        );
        let why = m
            .rollback(&Document::pck_crl("platform", None, t + 50))
            .unwrap();
        assert!(why.contains("no cRLNumber, 07 known"), "{why}");
        assert_eq!(
            m.rollback(&Document::pck_crl("platform", Some(vec![7]), t + 50)),
            None
        );
        // The other CA's CRL has its own name.
        assert_eq!(
            m.rollback(&Document::pck_crl("processor", None, t - 9)),
            None
        );
    }

    /// SECURITY: an entry is read as the document its name
    /// says. A TCB info or a QE identity without its evaluation, or with a
    /// cRLNumber; a CRL with an evaluation; a number not written as this
    /// crate writes it: each is a memory that cannot be read, refused whole,
    /// never taken as one that holds less.
    #[test]
    fn an_entry_that_is_not_its_documents_is_refused() {
        let with = |name: &str, entry: serde_json::Value| {
            let mut seen = serde_json::Map::new();
            seen.insert(name.into(), entry);
            CollateralMemory::from_json(&serde_json::json!({"schema": SCHEMA, "seen": seen}))
        };
        for (name, entry) in [
            (
                "tcb_info/early/00806f050000",
                serde_json::json!({"evaluation": 22, "issued_unix": 1}),
            ),
            (
                "root_crl",
                serde_json::json!({"crl_number_hex": "01", "issued_unix": 1}),
            ),
            ("pck_crl/platform", serde_json::json!({"issued_unix": 1})),
        ] {
            assert!(with(name, entry.clone()).is_ok(), "{name} {entry}");
        }
        for (name, entry, says) in [
            (
                "tcb_info/early/00806f050000",
                serde_json::json!({"issued_unix": 1}),
                "no evaluation",
            ),
            (
                "qe_identity/standard",
                serde_json::json!({"issued_unix": 1}),
                "no evaluation",
            ),
            (
                "qe_identity/early",
                serde_json::json!({"evaluation": 22, "crl_number_hex": "01", "issued_unix": 1}),
                "a cRLNumber",
            ),
            (
                "root_crl",
                serde_json::json!({"evaluation": 1, "crl_number_hex": "01", "issued_unix": 1}),
                "an evaluation",
            ),
            (
                "pck_crl/processor",
                serde_json::json!({"evaluation": 1, "issued_unix": 1}),
                "an evaluation",
            ),
            (
                "root_crl",
                serde_json::json!({"crl_number_hex": "0001", "issued_unix": 1}),
                "not as this crate writes it",
            ),
            (
                "root_crl",
                serde_json::json!({"crl_number_hex": "+1", "issued_unix": 1}),
                "not as this crate writes it",
            ),
            (
                "root_crl",
                serde_json::json!({"crl_number_hex": "AB", "issued_unix": 1}),
                "not as this crate writes it",
            ),
            (
                "root_crl",
                serde_json::json!({"crl_number_hex": "01"}),
                "issued_unix",
            ),
        ] {
            let e = with(name, entry.clone()).expect_err(says);
            assert!(e.contains(says), "{name} {entry}: {e}");
        }
    }

    /// SECURITY: a full memory takes no new name, and says
    /// so instead of forgetting: a key's documents are kept all or none, the
    /// memory unchanged when they are not. It still raises the documents it
    /// holds, and a memory at its cap reads back.
    #[test]
    fn a_full_memory_refuses_what_it_cannot_keep_and_raises_what_it_holds() {
        let mut m = CollateralMemory::new();
        let held =
            |i: usize, e: u64, at: u64| Document::tcb_info("early", &format!("{i:012x}"), e, at);
        for i in 0..MAX_ENTRIES - 1 {
            m.keep(&[held(i, 22, 1)]).unwrap();
        }
        // One place left, two new names: neither is kept, nor the held one raised.
        let before = m.clone();
        let e = m
            .keep(&[
                held(0, 23, 2),
                Document::tcb_info("standard", "00806f050000", 21, 1),
                Document::qe_identity("standard", 21, 1),
            ])
            .unwrap_err();
        assert!(e.contains("full") && e.contains("2 more"), "{e}");
        assert_eq!(m, before);
        // One new name fits; the same name twice is one name.
        let last = Document::qe_identity("standard", 21, 1);
        m.keep(&[last.clone(), last]).unwrap();
        assert_eq!(m.seen.len(), MAX_ENTRIES);
        // Full: a new name is refused, the names held are still raised.
        let e = m.keep(&[Document::root_crl(Some(vec![1]), 1)]).unwrap_err();
        assert!(e.contains("full") && e.contains("1 more"), "{e}");
        m.keep(&[held(0, 23, 2)]).unwrap();
        assert_eq!(m.newest("tcb_info/early/000000000000").evaluation, Some(23));
        assert_eq!(CollateralMemory::from_json(&m.to_json()).unwrap(), m);
        assert!(serde_json::to_vec(&m.to_json()).unwrap().len() <= MAX_BYTES);
    }
}
