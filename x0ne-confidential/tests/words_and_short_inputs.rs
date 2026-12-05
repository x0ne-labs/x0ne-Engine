//! What x0ne-confidential says to a reader, through its public API: the one-word names a
//! receipt trail carries for a lease, and the refusal of a TD quote or an SEV-SNP report cut
//! short, with the lengths that tell what went wrong.

use x0ne_confidential::lease::{LeaseDenied, LeaseProvenance};
use x0ne_confidential::snp_report::{self, SnpReportRejected, REPORT_LEN};
use x0ne_confidential::tdx_quote::{self, QuoteRejected};

/// 48 bytes of header and 584 of TD report body: the shortest TD quote.
const TD_QUOTE_MIN: usize = 632;

#[test]
fn a_lease_names_who_made_it_and_why_it_refused_in_one_word() {
    for (provenance, word) in [
        (LeaseProvenance::Model, "model"),
        (LeaseProvenance::Human, "human"),
        (LeaseProvenance::Verification, "verification"),
    ] {
        assert_eq!(provenance.as_str(), word, "{provenance:?}");
    }
    for (denied, word) in [
        (LeaseDenied::Expired, "expired"),
        (LeaseDenied::Exhausted, "exhausted"),
        (LeaseDenied::Revoked, "revoked"),
    ] {
        assert_eq!(denied.as_str(), word, "{denied:?}");
    }
}

#[test]
fn a_td_quote_shorter_than_its_header_is_refused_before_a_field_is_read() {
    for len in [0, 1, 47] {
        let refused = tdx_quote::check_header(&vec![0u8; len]).expect_err("a short header");
        assert_eq!(
            refused,
            QuoteRejected::TooShort {
                len,
                need: TD_QUOTE_MIN
            }
        );
        assert_eq!(
            refused.to_string(),
            format!("{len} bytes, a TD quote has {TD_QUOTE_MIN}")
        );
    }
}

#[test]
fn a_td_quote_shorter_than_header_and_body_is_refused_with_both_lengths() {
    for len in [0, 48, TD_QUOTE_MIN - 1] {
        let refused = tdx_quote::parse(&vec![0u8; len]).expect_err("a short quote");
        assert_eq!(
            refused,
            QuoteRejected::TooShort {
                len,
                need: TD_QUOTE_MIN
            }
        );
        assert_eq!(
            refused.to_string(),
            format!("{len} bytes, a TD quote has {TD_QUOTE_MIN}")
        );
    }
}

#[test]
fn an_sev_snp_report_of_another_length_is_refused_with_both_lengths() {
    assert_eq!(REPORT_LEN, 1184);
    for len in [0, REPORT_LEN - 1, REPORT_LEN + 1] {
        let refused = snp_report::parse(&vec![0u8; len]).expect_err("a report of another length");
        assert_eq!(
            refused,
            SnpReportRejected::WrongLength {
                len,
                need: REPORT_LEN
            }
        );
        assert_eq!(
            refused.to_string(),
            format!("an SEV-SNP report is 1184 bytes, got {len}")
        );
    }
}
