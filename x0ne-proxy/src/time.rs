//! UTC dates for monthly quotas, without a calendar crate.

/// Seconds since the epoch.
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Milliseconds since the epoch.
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// (year, month, day) of a day count since 1970-01-01 (H. Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Days since 1970-01-01 of a civil date.
pub(crate) fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(m);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `YYYY-MM` of an instant, UTC.
pub fn month_of(unix: u64) -> String {
    let (y, m, _) = civil_from_days((unix / 86_400) as i64);
    format!("{y:04}-{m:02}")
}

/// The first second of the month after the one `unix` is in, UTC.
pub fn next_month_start(unix: u64) -> u64 {
    let (y, m, _) = civil_from_days((unix / 86_400) as i64);
    let (y, m) = if m == 12 { (y + 1, 1) } else { (y, m + 1) };
    (days_from_civil(y, m, 1) * 86_400) as u64
}

/// Whether `s` is a day of the calendar, written YYYY-MM-DD.
pub fn is_date(s: &str) -> bool {
    let number = |at: std::ops::Range<usize>| s.get(at)?.parse::<u32>().ok();
    let (Some(y), Some(m), Some(d)) = (number(0..4), number(5..7), number(8..10)) else {
        return false;
    };
    // Read back from its day: a day its month does not have comes back as another date.
    let (y, m, d) = civil_from_days(days_from_civil(y.into(), m, d));
    format!("{y:04}-{m:02}-{d:02}") == s
}

/// RFC 3339 of an instant, UTC, to the second.
pub fn rfc3339(unix: u64) -> String {
    let (y, m, d) = civil_from_days((unix / 86_400) as i64);
    let s = unix % 86_400;
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        s / 3600,
        (s / 60) % 60,
        s % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn months_and_their_ends() {
        // 2026-11-18T12:00:00Z and 2026-12-31T23:59:59Z, computed with `date -u -d`.
        assert_eq!(month_of(1_795_003_200), "2026-11");
        assert_eq!(rfc3339(1_795_003_200), "2026-11-18T12:00:00Z");
        assert_eq!(next_month_start(1_795_003_200), 1_796_083_200);
        assert_eq!(rfc3339(1_796_083_200), "2026-12-01T00:00:00Z");
        assert_eq!(month_of(1_798_761_599), "2026-12");
        assert_eq!(
            rfc3339(next_month_start(1_798_761_599)),
            "2027-01-01T00:00:00Z"
        );
        assert_eq!(month_of(951_782_400), "2000-02"); // 2000-02-29
        assert_eq!(
            rfc3339(next_month_start(951_782_400)),
            "2000-03-01T00:00:00Z"
        );
    }

    #[test]
    fn a_date_is_a_day_of_the_calendar_written_in_full() {
        for s in ["2026-12-01", "2026-12-31", "2028-02-29", "2000-02-29"] {
            assert!(is_date(s), "{s}");
        }
        for s in [
            "2026-02-31",
            "2026-02-29",
            "2100-02-29",
            "2026-04-31",
            "2026-00-10",
            "2026-13-01",
            "2026-01-00",
            "2026-01-32",
            "2026/01/01",
            "2026-1-01",
            "2026-01-011",
            "+026-01-01",
            "01/12/2026",
            "2026-01-é",
            "",
        ] {
            assert!(!is_date(s), "{s}");
        }
    }
}
