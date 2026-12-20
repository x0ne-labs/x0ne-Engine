//! The floor of the caller's memory of Intel's collateral
//! (`collateral_memory::FLOOR`) holds three numbers, and this test holds each
//! equal to the highest in the repository's fixtures
//! (`x0ne-infer/tests/pcs_live/`): the `tcbEvaluationDataNumber` of the TCB
//! infos and QE identities per channel, and the root CA CRL's `cRLNumber`. A
//! release that vendors a document with a higher number without raising the
//! floor fails here, and a floor above every fixture, which could refuse
//! Intel's own current documents, fails too. So the floor's numbers move with
//! each release, as the trusted root TUF ships with a client (TUF
//! specification 1.0.37, section 5.2). It compares no date: the floor holds
//! none, and a fixture with a later issueDate or thisUpdate under the same
//! number passes without a change.

use std::path::{Path, PathBuf};
use x0ne_sdk::collateral_memory::FLOOR;
use x509_parser::prelude::FromDer;
use x509_parser::revocation_list::CertificateRevocationList;

fn pcs_live() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../x0ne-infer/tests/pcs_live")
}

/// Every file under `dir`, recursively.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            out.extend(files(&p));
        } else {
            out.push(p);
        }
    }
    out.sort();
    out
}

/// The channel a fixture was fetched on, by its name: `_early`, `_standard`,
/// or neither, which PCS answers as `standard` (`tcb::pcs_tcb_url_for`).
fn channel(name: &str) -> &'static str {
    if name.contains("_early") {
        "early"
    } else {
        "standard"
    }
}

#[test]
fn the_floor_is_the_newest_of_intels_documents_in_the_fixtures() {
    let mut newest = std::collections::BTreeMap::<&str, u64>::new();
    let mut read = 0;
    for p in files(&pcs_live()) {
        let name = p.file_name().unwrap().to_str().unwrap().to_string();
        let kind = if name.starts_with("tcb_info") {
            "tcbInfo"
        } else if name.starts_with("qe_identity") {
            "enclaveIdentity"
        } else {
            continue;
        };
        if !p
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        let body: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let evaluation = body[kind]["tcbEvaluationDataNumber"]
            .as_u64()
            .unwrap_or_else(|| panic!("{}: no tcbEvaluationDataNumber", p.display()));
        let e = newest.entry(channel(&name)).or_default();
        *e = (*e).max(evaluation);
        read += 1;
    }
    assert!(read >= 9, "{read} of Intel's documents read");
    assert_eq!(
        newest.get("early"),
        Some(&FLOOR.early_evaluation),
        "the early floor is not the newest early fixture: raise FLOOR in \
         x0ne-sdk/src/collateral_memory.rs to it"
    );
    assert_eq!(
        newest.get("standard"),
        Some(&FLOOR.standard_evaluation),
        "the standard floor is not the newest standard fixture"
    );

    let mut root_numbers = Vec::new();
    for p in files(&pcs_live()) {
        let name = p.file_name().unwrap().to_str().unwrap();
        if !name.starts_with("root_ca_crl") {
            continue;
        }
        let der = std::fs::read(&p).unwrap();
        let (_, crl) = CertificateRevocationList::from_der(&der).unwrap();
        let n = crl
            .crl_number()
            .unwrap_or_else(|| panic!("{}: no cRLNumber", p.display()));
        root_numbers.push(u64::try_from(n).expect("a small cRLNumber"));
    }
    assert!(
        !root_numbers.is_empty(),
        "no root CA CRL among the fixtures"
    );
    assert_eq!(
        root_numbers.iter().max(),
        Some(&FLOOR.root_crl_number),
        "the root CRL floor is not the newest root CA CRL fixture"
    );
}
