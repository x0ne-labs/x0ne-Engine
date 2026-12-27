//! Checks shared by doc_claims.rs and the pin scripts' tests, run on this tree
//! or on a pinned copy of it: each rule is held in one place, so that a tree
//! the pin scripts' tests accept is one `make ci` accepts (rustfmt, and
//! doc_claims' rule on the texts). Also the git trees those tests pin, and
//! the stand-in for a check built from a tree's HEAD.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

/// A text read as prose: each line without the blockquote markers at its
/// start, each link read as its text alone (`[archive key](docs/cloud.md)`
/// reads "archive key", a reference link `[text][label]` too), without the
/// marks of Markdown emphasis and code (`*`, `` ` ``, and `_` but inside a
/// word, as in `archive_key`), its whitespace flattened, in lower case.
/// Prose wraps differently from file to file, and a phrase wrapped onto a
/// quoted line, marked as code or made a link, still says the phrase.
pub fn flat(text: &str) -> String {
    flat_cased(text).to_lowercase()
}

/// `flat` without the lower case: the text as the claim register writes a
/// unit, in the case of its file. `flat` is this in lower case.
pub fn flat_cased(text: &str) -> String {
    let mut lines = String::with_capacity(text.len());
    for line in text.lines() {
        let mut line = line.trim_start();
        while let Some(rest) = line.strip_prefix('>') {
            line = rest.trim_start();
        }
        lines.push_str(line);
        lines.push('\n');
    }
    let chars: Vec<char> = link_texts(&lines).chars().collect();
    let mut prose = String::with_capacity(chars.len());
    for (i, &c) in chars.iter().enumerate() {
        let in_word = i > 0
            && chars[i - 1].is_alphanumeric()
            && chars.get(i + 1).is_some_and(|n| n.is_alphanumeric());
        if c == '*' || c == '`' || (c == '_' && !in_word) {
            continue;
        }
        prose.push(c);
    }
    prose.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `text` with each Markdown link replaced by its text: `[text](target)`,
/// the target without whitespace, and `[text][label]`, the label on one
/// line. A link inside a link's text (a badge) is read the same way. Other
/// brackets stay as they are.
fn link_texts(text: &str) -> String {
    /// The byte just past the `close` that matches the `open` at `at`, if
    /// one does within `limit` bytes and `ok` holds for each char between.
    fn matching(
        text: &str,
        at: usize,
        (open, close): (char, char),
        limit: usize,
        ok: impl Fn(char) -> bool,
    ) -> Option<usize> {
        let mut depth = 0usize;
        for (i, c) in text[at..].char_indices().take_while(|&(i, _)| i < limit) {
            if c == open {
                depth += 1;
            } else if c == close {
                depth -= 1;
                if depth == 0 {
                    return Some(at + i + c.len_utf8());
                }
            } else if !ok(c) {
                return None;
            }
        }
        None
    }
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while let Some(off) = text[at..].find('[') {
        let open = at + off;
        out.push_str(&text[at..open]);
        let link = matching(text, open, ('[', ']'), 1000, |_| true).and_then(|end| {
            let rest = &text[end..];
            let target = if rest.starts_with('(') {
                matching(text, end, ('(', ')'), 1000, |c| !c.is_whitespace())
            } else if rest.starts_with('[') {
                matching(text, end, ('[', ']'), 200, |c| c != '\n')
            } else {
                None
            };
            target.map(|past| (end, past))
        });
        match link {
            Some((end, past)) => {
                out.push_str(&link_texts(&text[open + 1..end - 1]));
                at = past;
            }
            None => {
                out.push('[');
                at = open + 1;
            }
        }
    }
    out.push_str(&text[at..]);
    out
}

/// The last release whose tree pinned nothing (2026-11-07). The archive key
/// (2026-12-02) and the log (2026-12-06) were pinned after it: CHANGELOG.md
/// says so above its section, in the Unreleased part while no release
/// carried them, then in the section of the release that did (0.2.0-beta.8).
pub const LAST_RELEASE_BEFORE_PINS: &str = "0.2.0-beta.7";

/// CHANGELOG.md down to the section of `LAST_RELEASE_BEFORE_PINS`: the
/// Unreleased part and the sections of the releases made since.
pub fn changelog_since_pins(changelog: &str) -> Result<&str, String> {
    let heading = format!("\n## {LAST_RELEASE_BEFORE_PINS} ");
    let at = changelog
        .find(&heading)
        .ok_or_else(|| format!("CHANGELOG.md: no section {LAST_RELEASE_BEFORE_PINS}"))?;
    Ok(&changelog[..at])
}

/// While no archive key is pinned, docs/cloud.md, THREAT_MODEL.md and
/// CHANGELOG.md say so; once one is, the first two say it no more. CHANGELOG.md
/// keeps its released entries as they were published: the pin is said above
/// the section of the last release before it (`changelog_since_pins`), in the
/// Unreleased part or in a section released since. `read` reads a file of the
/// tree by its relative path.
pub fn archive_key_status(read: &dyn Fn(&str) -> String) -> Result<(), String> {
    const NONE: &str = "this source tree pins no archive key";
    const PINNED: &str = "the x0ne archive key is pinned since";
    let key = read("x0ne-infer/src/archive_key.rs");
    let unpinned = key.contains("pub const RELEASE: Option<Pin> = None;");
    if !unpinned && !key.contains("pub const RELEASE: Option<Pin> = Some(") {
        return Err("archive_key.rs: RELEASE is neither None nor Some(...)".into());
    }
    for rel in ["docs/cloud.md", "x0ne-infer/THREAT_MODEL.md"] {
        if flat(&read(rel)).contains(NONE) != unpinned {
            return Err(format!(
                "{rel}: \"{NONE}\" must be there exactly while archive_key::RELEASE is None"
            ));
        }
    }
    let changelog = read("CHANGELOG.md");
    let since = flat(changelog_since_pins(&changelog)?);
    if unpinned && !flat(&changelog).contains(NONE) {
        return Err(format!(
            "CHANGELOG.md: \"{NONE}\" is gone while RELEASE is None"
        ));
    }
    if !unpinned && since.contains(NONE) {
        return Err(format!(
            "CHANGELOG.md: above {LAST_RELEASE_BEFORE_PINS} it says \"{NONE}\" while RELEASE is Some"
        ));
    }
    if since.contains(PINNED) == unpinned {
        return Err(format!(
            "CHANGELOG.md: above {LAST_RELEASE_BEFORE_PINS} it says \"{PINNED}\" exactly while RELEASE is Some"
        ));
    }
    Ok(())
}

/// The texts the pin scripts rewrite beside the sources: every public text
/// that holds a sentence whose truth follows a pin. CHANGELOG.md is not
/// among them: its released entries are history, and a pin adds an entry.
pub const PIN_TEXTS: &[&str] = &[
    "README.md",
    "FEATURES.md",
    "FEATURES.toml",
    "ci/features.py",
    "docs/README.md",
    "docs/attested-channel.md",
    "docs/benchmarks.md",
    "docs/cloud.md",
    "docs/hardware-runs.md",
    "docs/pinning.md",
    "docs/sdk-e2e.md",
    "docs/verification.md",
    "x0ne-infer/THREAT_MODEL.md",
];

/// When a sentence about the pins is in a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Said {
    /// While no archive key is pinned.
    NoKey,
    /// While the archive key is pinned and the log is not.
    KeyNoLog,
    /// While no log is pinned, the archive key pinned or not.
    NoLog,
    /// Once the archive key is pinned.
    Key,
    /// Once the archive key and the log are pinned.
    Both,
}

const BOTH_LISTS: &[&str] = &["FEATURES.toml", "FEATURES.md"];
const HEADNOTE: &[&str] = &["ci/features.py", "FEATURES.md"];

/// Each sentence whose truth follows a pin (flattened, lower case), the
/// files that hold it, and when: scripts/pin-archive-key.sh and
/// scripts/pin-transparency-log.sh rewrite them, and a sentence added to a
/// text without its rewrite is caught by `sweep_public_texts`.
/// README.md's status moved to docs/limitations.md ("What is left, in
/// full") on 2026-12-09, after both pins, and its rows with it: the scripts,
/// which refuse a tree that pins a key, still name README.md for the texts
/// they would rewrite in a tree that pins nothing. What the key pin wrote
/// in the words of `NO_RELEASE_PIN_RAN` has no row since the run of
/// 2026-12-07, which made it false: `release_relay_ran` holds those texts.
pub const PIN_SENTENCES: &[(&[&str], Said, &str)] = &[
    (&["docs/limitations.md"], Said::NoKey, "it pins no release key and no log"),
    (&["docs/limitations.md"], Said::NoKey, "no image is published and no release key is pinned"),
    (
        &["docs/limitations.md"],
        Said::NoKey,
        "a relay that pins the release archive key waits for the signing ceremony",
    ),
    (
        &["docs/limitations.md"],
        Said::NoKey,
        "the archive key's signing ceremony, a public transparency log and a published image",
    ),
    (&["docs/limitations.md"], Said::NoKey, "pins no archive key (exit 99)"),
    (&["docs/limitations.md"], Said::KeyNoLog, "it pins the release key but no log"),
    (
        &["docs/limitations.md"],
        Said::KeyNoLog,
        "no image is published and no transparency log is pinned",
    ),
    (&["docs/limitations.md"], Said::KeyNoLog, "but no transparency log (exit 100)"),
    (
        &["docs/limitations.md"],
        Said::NoLog,
        "stops before it asks for the cloud token and creates nothing (exit 95)",
    ),
    (
        &["docs/limitations.md"],
        Said::NoLog,
        "a release build of the sdk without test-anchor admits no image reference yet",
    ),
    (&["docs/limitations.md"], Said::NoLog, "a public transparency log and a published image"),
    (&["docs/limitations.md"], Said::Key, "pins the x0ne archive key with primary"),
    (
        &["docs/limitations.md"],
        Said::Both,
        "only signed by the key and shown in the log it pins, and no image is published yet",
    ),
    (
        &["docs/limitations.md"],
        Said::Both,
        "takes only a reference signed by the key and shown in the log that it pins",
    ),
    (
        &["docs/limitations.md"],
        Said::Both,
        "no image is published for a release build of the sdk to admit",
    ),
    (
        &["docs/limitations.md"],
        Said::Both,
        "path, a published image; signed distribution of the sdk",
    ),
    (
        &["docs/README.md"],
        Said::NoKey,
        "no archive key is pinned, no image published",
    ),
    (
        &["docs/README.md"],
        Said::KeyNoLog,
        "no transparency log is pinned, no image published",
    ),
    (
        &["docs/README.md"],
        Said::Both,
        "from this source tree yet: no image published",
    ),
    (
        &["docs/attested-channel.md"],
        Said::NoKey,
        "has run, on real hardware or anywhere",
    ),
    (
        &["docs/attested-channel.md"],
        Said::NoKey,
        "pins no archive key, so it refuses every image reference",
    ),
    (
        &["docs/attested-channel.md"],
        Said::NoKey,
        "a release relay of this tree that checks the reference's signature, built before the signing ceremony without debug assertions and without test-archive-key, pins no key and refuses every reference",
    ),
    (&["docs/attested-channel.md"], Said::NoLog, "it pins no transparency log"),
    (
        &["docs/attested-channel.md"],
        Said::Key,
        "a release relay of this tree that checks the reference's signature, built before then without debug assertions and without test-archive-key, pins none and refuses every reference",
    ),
    (
        &["docs/benchmarks.md"],
        Said::NoKey,
        "a relay that pins the release archive key waits for the signing ceremony",
    ),
    (
        &["docs/verification.md"],
        Said::NoKey,
        "before which no release archive key is pinned",
    ),
    (
        &["docs/verification.md"],
        Said::Key,
        "it stays test provenance: no measurements file before 0.2.0-beta.10's has release provenance",
    ),
    (
        &["docs/sdk-e2e.md"],
        Said::NoKey,
        "until x0ne's archive key and log are pinned (the signing ceremony)",
    ),
    (
        &["docs/sdk-e2e.md"],
        Said::KeyNoLog,
        "until x0ne's log is pinned as its archive key is",
    ),
    (
        &["docs/sdk-e2e.md"],
        Said::Both,
        "both pinned: that of x0ne-cvm 0.2.17, in x0ne proxy's pins",
    ),
    (&["docs/cloud.md"], Said::NoKey, "no release key is pinned yet"),
    (
        &["docs/cloud.md"],
        Said::NoKey,
        "until the archive key and the log are pinned",
    ),
    (
        &["docs/cloud.md"],
        Said::NoKey,
        "pins no archive key, so it refuses every image reference",
    ),
    (
        &["docs/cloud.md"],
        Said::KeyNoLog,
        "until the log is pinned as the archive key is",
    ),
    (&["docs/cloud.md"], Said::KeyNoLog, "but it pins no transparency log"),
    (&["docs/cloud.md"], Said::NoLog, "this source tree pins no log"),
    (&["docs/cloud.md"], Said::NoLog, "x0ne runs no public log"),
    (
        &["docs/cloud.md"],
        Said::Key,
        "(signed by the x0ne archive key, pinned since ",
    ),
    (
        &["docs/cloud.md"],
        Said::Both,
        "the archive key and the log are pinned (the status at the top of this page) and no image is published",
    ),
    (&["docs/cloud.md"], Said::Both, "this source tree pins the log"),
    (&["docs/pinning.md"], Said::NoLog, "no log runs yet"),
    (&["docs/pinning.md"], Said::NoLog, "this tree pins no log"),
    (&["docs/pinning.md"], Said::Both, "this tree pins the log"),
    (
        &["docs/hardware-runs.md"],
        Said::NoLog,
        "no public log or witness is pinned",
    ),
    (
        &["x0ne-infer/THREAT_MODEL.md"],
        Said::NoKey,
        "no release archive key is pinned",
    ),
    (
        &["x0ne-infer/THREAT_MODEL.md"],
        Said::NoKey,
        "no release key or release measurements exist yet",
    ),
    (
        &["x0ne-infer/THREAT_MODEL.md"],
        Said::NoLog,
        "this source tree pins no log",
    ),
    (&["x0ne-infer/THREAT_MODEL.md"], Said::NoLog, "no release log exists"),
    (&["x0ne-infer/THREAT_MODEL.md"], Said::NoLog, "no public log exists"),
    (
        &["x0ne-infer/THREAT_MODEL.md"],
        Said::Key,
        "and release measurements exist since 0.2.0-beta.10 only",
    ),
    (
        &["x0ne-infer/THREAT_MODEL.md"],
        Said::Both,
        "and no public log has been read over the network",
    ),
    (HEADNOTE, Said::NoKey, "no release key is pinned and no external audit"),
    (
        HEADNOTE,
        Said::KeyNoLog,
        "no transparency log is pinned and no external audit",
    ),
    (
        HEADNOTE,
        Said::Both,
        "no vm image is published and no external audit",
    ),
    (BOTH_LISTS, Said::NoKey, "no release key pinned, no published image"),
    (
        BOTH_LISTS,
        Said::NoKey,
        "a relay that pins the release archive key waits for the signing ceremony",
    ),
    (
        BOTH_LISTS,
        Said::NoKey,
        "this source tree pins no release archive key",
    ),
    (BOTH_LISTS, Said::NoKey, "release false, until the signing ceremony"),
    (
        BOTH_LISTS,
        Said::NoKey,
        "planned: the archive key's signing ceremony",
    ),
    (BOTH_LISTS, Said::NoKey, "(release is none)"),
    (
        BOTH_LISTS,
        Said::NoKey,
        "a release key, a signed distribution, a published image",
    ),
    (
        BOTH_LISTS,
        Said::KeyNoLog,
        "it pins no transparency log, so its release relay still refuses every reference (100)",
    ),
    (BOTH_LISTS, Said::NoLog, "docs/pinning.md (no public log)"),
    (BOTH_LISTS, Said::NoLog, "test log only, no public log;"),
    (BOTH_LISTS, Said::NoLog, "only a test log exists today"),
    (
        BOTH_LISTS,
        Said::NoLog,
        "planned: a public transparency log with witnesses",
    ),
    (BOTH_LISTS, Said::NoLog, "a public log of every image reference"),
    (
        BOTH_LISTS,
        Said::Key,
        "this source tree pins the x0ne archive key since",
    ),
    (BOTH_LISTS, Said::Key, "the archive key is pinned since"),
    (
        BOTH_LISTS,
        Said::Key,
        "release false: no measurements file before 0.2.0-beta.10's has release provenance",
    ),
    (BOTH_LISTS, Said::Key, "signed binaries and a published image"),
    (BOTH_LISTS, Said::Both, "it pins the transparency log since"),
    (
        BOTH_LISTS,
        Said::Both,
        "the transparency log of image references is pinned since",
    ),
    (BOTH_LISTS, Said::Both, "planned: a relay run by a third party."),
    (
        BOTH_LISTS,
        Said::Both,
        "docs/pinning.md (no public log has been read over the network)",
    ),
];

/// What the key pin wrote of the release relay, true when it was written.
/// A relay built `--release` ran on 2026-10-17, on the operator's machine,
/// in a container, while the H100 ran the TD (bench/results/README.md);
/// what had not run on real hardware was a relay that pins the release
/// archive key. A sentence a pin writes that says a relay has not run says
/// it in these words (`relay_sentences_written`). One ran on 2026-12-07
/// (`RELEASE_PIN_RAN`): no public text says these words since
/// (`release_relay_ran`).
pub const NO_RELEASE_PIN_RAN: &str =
    "no relay that pins the release archive key has run on real hardware";

/// What the texts say of the release relay since the run of 2026-12-07,
/// dated in docs/hardware-runs.md (`RELEASE_RUN_ENTRY`): its relay pinned
/// the release archive key and the release log, and the session served.
pub const RELEASE_PIN_RAN: &str =
    "a relay that pins the release archive key ran on real hardware on 2026-12-07";

/// The texts that said `NO_RELEASE_PIN_RAN` until the run of 2026-12-07:
/// each says `RELEASE_PIN_RAN` since (`release_relay_ran`).
pub const RELEASE_PIN_RAN_IN: &[&str] = &[
    "docs/limitations.md",
    "docs/benchmarks.md",
    "docs/attested-channel.md",
    "FEATURES.toml",
    "FEATURES.md",
];

/// The start of the entry of the run of 2026-12-07 in "Proven on
/// hardware" (docs/hardware-runs.md).
pub const RELEASE_RUN_ENTRY: &str = "\n- 2026-12-07, GCP `a3-highgpu-1g`";

/// What a release relay of this tree that checks the reference's signature,
/// built before the log pin, does, in the
/// words the log pin writes (flattened): `bin/proxy.rs` checks the archive
/// key before the log, so 99 for one built before the key was pinned, 100
/// for one built after.
pub const BUILT_BEFORE_THE_LOG: &str = "refuses every reference: with 99 if it was built \
     before the archive key was pinned, with 100 after";

/// The sentences of a flattened text: each ends at `.`, `!` or `?` before a
/// space, or at the end of the text. A colon or a semicolon does not end
/// one: "Release relays: none has run" is one sentence, about relays.
pub fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut from = 0;
    for (at, c) in text.char_indices() {
        let end = at + c.len_utf8();
        if matches!(c, '.' | '!' | '?')
            && text[end..].chars().next().is_none_or(char::is_whitespace)
        {
            out.push(text[from..end].trim());
            from = end;
        }
    }
    out.push(text[from..].trim());
    out.retain(|s| !s.is_empty());
    out
}

/// How far apart, in words, a relay, its run and the denial may stand in
/// one sentence: a sentence no longer ends at a colon or a semicolon, and a
/// long one holds clauses about other things ("the SDK ran in node, not in
/// a tab"). The words of `NO_RELEASE_PIN_RAN` span 9.
const RELAY_WINDOW: usize = 15;

/// Whether the flattened `sentence` says that a relay has not run. Its
/// words are cut at whitespace, each without the punctuation at its ends
/// (a path such as `hardware-runs.md` is one word). It names a relay
/// ("relay", "relays", or their possessive) and, within `RELAY_WINDOW`
/// words of it, either "yet to run" or "yet to be run", or a run of it and
/// a denial ("no", "not", "never", "none", "nothing", "nor", "neither",
/// "without", or a word ending in "n't") that comes before the run. A run
/// is "ran"; "run" after an auxiliary or a denial ("has", "have", "had",
/// "be", "been", "being", "is", "are", "was", "were", "not", "never",
/// "ever", "yet", a word ending in "n't"); "runs" after a relay, "it",
/// "that", "which" or an adverb ("never", "not", "yet", "ever", "still",
/// "also", "only", a word ending in "n't"); "running" after an auxiliary, a
/// relay or "still"; or "run" among the three words after a relay's
/// possessive ("the release relay's first run has not happened"), whose
/// denial may follow it.
pub fn says_a_relay_has_not_run(sentence: &str) -> bool {
    let words: Vec<&str> = sentence
        .split_whitespace()
        .map(|w| {
            w.trim_start_matches(|c: char| !c.is_alphanumeric())
                .trim_end_matches(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '\u{2019}'))
        })
        .filter(|w| !w.is_empty())
        .collect();
    let negative = |w: &str| w.ends_with("n't") || w.ends_with("n\u{2019}t");
    let relay = |w: &str| matches!(w, "relay" | "relays");
    let possessive = |w: &str| {
        ["'s", "\u{2019}s", "'", "\u{2019}"]
            .iter()
            .find_map(|s| w.strip_suffix(s))
            .is_some_and(relay)
    };
    let auxiliary = |w: &str| {
        matches!(
            w,
            "has"
                | "have"
                | "had"
                | "be"
                | "been"
                | "being"
                | "is"
                | "are"
                | "was"
                | "were"
                | "not"
                | "never"
                | "ever"
                | "yet"
        ) || negative(w)
    };
    let relays: Vec<usize> = (0..words.len())
        .filter(|&i| relay(words[i]) || possessive(words[i]))
        .collect();
    // Each run: where it stands, and whether it is the run of a possessive.
    let runs: Vec<(usize, bool)> = (0..words.len())
        .filter_map(|i| {
            let before = if i > 0 { words[i - 1] } else { "" };
            let of_possessive =
                words[i] == "run" && words[i.saturating_sub(3)..i].iter().any(|w| possessive(w));
            let verb = match words[i] {
                "ran" => true,
                "run" => auxiliary(before),
                "runs" => {
                    relay(before)
                        || negative(before)
                        || matches!(
                            before,
                            "it" | "that"
                                | "which"
                                | "never"
                                | "not"
                                | "yet"
                                | "ever"
                                | "still"
                                | "also"
                                | "only"
                        )
                }
                "running" => auxiliary(before) || relay(before) || before == "still",
                _ => false,
            };
            (verb || of_possessive).then_some((i, of_possessive))
        })
        .collect();
    let denials: Vec<usize> = (0..words.len())
        .filter(|&i| {
            matches!(
                words[i],
                "no" | "not" | "never" | "none" | "nothing" | "nor" | "neither" | "without"
            ) || negative(words[i])
        })
        .collect();
    let yet_to_run: Vec<usize> = (0..words.len())
        .filter(|&i| {
            words[i..].starts_with(&["yet", "to", "run"])
                || words[i..].starts_with(&["yet", "to", "be", "run"])
        })
        .collect();
    let near = |at: &[usize]| at.iter().max().unwrap() - at.iter().min().unwrap() <= RELAY_WINDOW;
    relays.iter().any(|&r| {
        yet_to_run.iter().any(|&y| near(&[r, y]))
            || runs.iter().any(|&(u, of_possessive)| {
                denials
                    .iter()
                    .any(|&d| (d < u || of_possessive) && near(&[r, u, d]))
            })
    })
}

/// What a rewrite of the file `rel` writes about a relay that has not run,
/// from `old` to `new` (its text before and after, flattened): each sentence
/// of `new` that is not in `old` and says a relay has not run must say it in
/// the words of `NO_RELEASE_PIN_RAN`. Each one that does not, as a line of
/// a message.
pub fn relay_sentences_written(rel: &str, old: &str, new: &str) -> Vec<String> {
    let before = sentences(old);
    let wrong = |s: &&str| {
        !before.contains(s) && says_a_relay_has_not_run(s) && !s.contains(NO_RELEASE_PIN_RAN)
    };
    sentences(new)
        .into_iter()
        .filter(wrong)
        .map(|s| {
            format!(
                "{rel}: writes that a relay has not run, not in the words \
                 {NO_RELEASE_PIN_RAN:?}: \"{s}\""
            )
        })
        .collect()
}

/// Why the words of `OLD_RELAY_SAID` are false in every state, for a message.
pub const RELAY_RAN: &str = "a relay built `--release` ran on 2026-10-17 \
     (bench/results/README.md)";

/// The old words for a relay that has not run, false in every state,
/// nothing pinned or both (`RELAY_RAN`): no public text says them but
/// inside a sentence of `RELAY_STAYS_TRUE`. Words, each read wherever it
/// stands, in the singular and the plural: `relay_sentences_written` holds
/// what a pin writes to the words of `NO_RELEASE_PIN_RAN`, these catch the
/// old words in any text. "A release relay waits for the signing ceremony"
/// says it too: no release relay has run yet.
pub const OLD_RELAY_SAID: &[&str] = &[
    "no release relay has run",
    "no release relay has ever run",
    "no release relay ran",
    "release relay has not run",
    "release relay has never run",
    "release relay has yet to run",
    "release relay has yet to be run",
    "release relay waits for the signing ceremony",
    "no release build of the relay has run",
    "no release relays have run",
    "no release relays have ever run",
    "no release relays ran",
    "release relays have not run",
    "release relays have never run",
    "release relays have yet to run",
    "release relays have yet to be run",
    "release relays wait for the signing ceremony",
    "no release builds of the relay have run",
    "no relay built --release",
    "no relays built --release",
];

/// Why the words of `BUILT_BEFORE_SAID` are false in every state, for a
/// message.
pub const BUILT_BEFORE: &str = "builds made before the signing ceremony took \
     references: the apt package of 2026-10-14 and the relay built `--release` on \
     2026-10-17 predate the reference signature check and took theirs unsigned, and a \
     debug build pins the TEST key; say \"a release relay of this tree that checks the \
     reference's signature, built before\"";

/// Words that say what every build made before a pin does, false in every
/// state (`BUILT_BEFORE`): what refuses every reference is a release relay
/// of this tree that checks the reference's signature, built before the pin.
/// No public text says them, nor any file
/// a pin writes.
pub const BUILT_BEFORE_SAID: &[&str] = &[
    "build made before the signing ceremony",
    "build made before that",
    "build made before then",
    "build made before it ",
    "build made before it,",
    "build made before it.",
    "build made before it;",
    "build made before it:",
    "build made before it)",
    "builds made before the signing ceremony",
    "builds made before that",
    "builds made before then",
    "builds made before it ",
    "builds made before it,",
    "builds made before it.",
    "builds made before it;",
    "builds made before it:",
    "builds made before it)",
    "relay built before the signing ceremony",
    "relay built before that",
    "relay built before then",
    "relay built before it ",
    "relay built before it,",
    "relay built before it.",
    "relay built before it;",
    "relay built before it:",
    "relay built before it)",
    "relays built before the signing ceremony",
    "relays built before that",
    "relays built before then",
    "relays built before it ",
    "relays built before it,",
    "relays built before it.",
    "relays built before it;",
    "relays built before it:",
    "relays built before it)",
];

/// The sentences with words of `OLD_RELAY_SAID` that are true: none yet.
pub const RELAY_STAYS_TRUE: &[StaysTrue] = &[];

/// What no public text says once the archive key is pinned: words, each
/// read wherever it stands, but inside a sentence of `KEY_STAYS_TRUE`.
/// "release is none" is the log's list alone: the texts that say no log is
/// pinned say it of `transparency::RELEASE`.
const NO_KEY_SAID: &[&str] = &[
    "no release key",
    "no release archive key",
    "pins no archive key",
    "pins no release",
    "pins no key",
    "no archive key is pinned",
    "archive key is not pinned",
    "no key is pinned",
    "waits for the signing ceremony",
    "until the signing ceremony",
    "archive_key::release is none",
    "(release is none)",
    "planned: the archive key",
    "until x0ne's archive key and log are pinned",
    "until the archive key and the log are pinned",
];

/// What no public text says once the log is pinned: words, each read
/// wherever it stands, but inside a sentence of `LOG_STAYS_TRUE`.
const NO_LOG_SAID: &[&str] = &[
    "pins no log",
    "no log is pinned",
    "no transparency log",
    "but no log",
    "no log runs yet",
    "x0ne runs no log",
    "no public log",
    "no release log exists",
    "only a test log exists",
    "planned: a public transparency log",
    "release is none",
    "log is pinned as",
];

/// A sentence that holds words of a stale list and stays true once the pin
/// is made: the files that hold it, the words that anchor it (flattened,
/// lower case, the stale words inside them) and why it stays true. It must
/// be in each of its files whenever its list is read: an exception that
/// outlives its sentence fails, it does not pass in silence.
pub type StaysTrue = (&'static [&'static str], &'static str, &'static str);

/// The sentences with words of `NO_KEY_SAID` that stay true once the
/// archive key is pinned.
const KEY_STAYS_TRUE: &[StaysTrue] = &[
    (
        &["docs/cloud.md"],
        "a release relay of this tree that checks the reference's signature, built before that without debug assertions and without test-archive-key, pins no key: it refuses every reference with 99",
        "what such a relay built before the pin does",
    ),
    (
        &["docs/cloud.md"],
        "the texts that say no key is pinned name the fingerprint",
        "what the pin script does",
    ),
    (
        &["docs/sdk-e2e.md"],
        "a release build of this tree without test-anchor that checks the reference's signature, made before the signing ceremony, pins no key and no log, and refuses every reference",
        "what such a build made before the pins does",
    ),
    (
        &["x0ne-sdk/src/lib.rs"],
        "a release build of this tree without test-anchor that checks the reference's signature, made before the signing ceremony, pins no key and admits no reference",
        "what such a build made before the pin does",
    ),
];

/// The sentences with words of `NO_KEY_SAID` that stay true while the
/// archive key is pinned and the log is not: the log pin rewrites them.
const KEY_STAYS_TRUE_WHILE_NO_LOG: &[StaysTrue] = &[(
    &["docs/cloud.md", "x0ne-infer/THREAT_MODEL.md"],
    "a release relay built from it refuses every reference, with 99 while the archive key is not pinned and with 100 once it is",
    "what a release relay of a tree that pins no log does, the key pinned or not",
)];

/// The sentences with words of `NO_LOG_SAID` that stay true once the log is
/// pinned.
const LOG_STAYS_TRUE: &[StaysTrue] = &[
    (
        &["docs/cloud.md"],
        "a release relay of this tree that checks the reference's signature, built before that without debug assertions and without test-archive-key, pins no log and refuses every reference: with 99 if it was built before",
        "what such a relay built before the pin does",
    ),
    (
        &["x0ne-infer/THREAT_MODEL.md"],
        "a build that pins no log refuses every reference",
        "what a build without the log does",
    ),
    (
        &[
            "FEATURES.toml",
            "FEATURES.md",
            "docs/pinning.md",
            "x0ne-infer/THREAT_MODEL.md",
        ],
        "no public log has been read over the network",
        "a pin reads no log, and no recorded run has read a public one over the network",
    ),
    (
        &["docs/model-key.md"],
        "no transparency log of releases yet",
        "the release of a model owner's key, which no log records",
    ),
    (
        &["x0ne-ohttp/README.md"],
        "no transparency log: the node set's digest is given to the client",
        "the OHTTP node set, which no log records",
    ),
];

/// (the archive key is pinned, the log is pinned), read from the sources.
pub fn pins(read: &dyn Fn(&str) -> String) -> Result<(bool, bool), String> {
    let mut state = [false; 2];
    for (i, rel) in [
        "x0ne-infer/src/archive_key.rs",
        "x0ne-infer/src/transparency.rs",
    ]
    .iter()
    .enumerate()
    {
        let src = read(rel);
        let none = src.contains("pub const RELEASE: Option<Pin> = None;");
        if !none && !src.contains("pub const RELEASE: Option<Pin> = Some(") {
            return Err(format!("{rel}: RELEASE is neither None nor Some(...)"));
        }
        state[i] = !none;
    }
    Ok((state[0], state[1]))
}

/// Every sentence of `PIN_SENTENCES` is in its files exactly in the state
/// it is true in: nothing pinned, the archive key alone, the key and the
/// log; and README.md, whose status moved to docs/limitations.md, holds
/// none of that file's, in any state. `read` reads a file of the tree by its
/// relative path.
pub fn pin_sentences(read: &dyn Fn(&str) -> String) -> Result<(), String> {
    let (key, log) = pins(read)?;
    let mut wrong = Vec::new();
    let readme = flat(&read("README.md"));
    for (files, _, sentence) in PIN_SENTENCES {
        if files.contains(&"docs/limitations.md") && readme.contains(sentence) {
            wrong.push(format!(
                "README.md: {sentence:?} is there: the status that says it is docs/limitations.md's"
            ));
        }
    }
    for (files, said, sentence) in PIN_SENTENCES {
        let due = match said {
            Said::NoKey => !key,
            Said::KeyNoLog => key && !log,
            Said::NoLog => !log,
            Said::Key => key,
            Said::Both => key && log,
        };
        for rel in *files {
            if flat(&read(rel)).contains(sentence) != due {
                wrong.push(format!(
                    "{rel}: {sentence:?} is {} (archive key pinned: {key}, log pinned: {log}; it is said {said:?})",
                    if due { "missing" } else { "still there" }
                ));
            }
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

/// `text` around the byte `at`, for a message: some sixty characters on
/// each side of the `len` bytes there.
fn around(text: &str, at: usize, len: usize) -> &str {
    let from = text[..at]
        .char_indices()
        .rev()
        .nth(60)
        .map_or(0, |(i, _)| i);
    let to = text[at..]
        .char_indices()
        .nth(len + 60)
        .map_or(text.len(), |(i, _)| at + i);
    &text[from..to]
}

/// The words of `said` in `text`, the flattened public text of `rel`, that
/// no sentence of `stays` listed for `rel` holds, and each sentence of
/// `stays` listed for `rel` that is not in `text`: each as a line of a
/// message that gives `why` the words are wrong.
pub fn stale_words(
    rel: &str,
    text: &str,
    said: &[&str],
    stays: &[StaysTrue],
    why: &str,
) -> Vec<String> {
    let mut wrong = Vec::new();
    let mut spans = Vec::new();
    for (files, sentence, _) in stays {
        if !files.contains(&rel) {
            continue;
        }
        let before = spans.len();
        spans.extend(
            text.match_indices(*sentence)
                .map(|(at, s)| (at, at + s.len())),
        );
        if spans.len() == before {
            wrong.push(format!(
                "{rel}: {why}, and the sentence listed as staying true is not there: \
                 {sentence:?}"
            ));
        }
    }
    for stale in said {
        for (at, _) in text.match_indices(stale) {
            if spans
                .iter()
                .any(|&(from, to)| from <= at && at + stale.len() <= to)
            {
                continue;
            }
            wrong.push(format!(
                "{rel}: {why}, and it says {stale:?}: \"...{}...\"",
                around(text, at, stale.len())
            ));
        }
    }
    wrong
}

/// Every text of the tree at `root` the claim register reads
/// (`claim_files`, each read by `read`), held to the register in the state
/// of the pins, `key` and `log`: every unit that names a pin is listed for
/// its file in that state, and every unit listed in that state is there
/// (`register_check`; a failure says how to mend it, `register_failure`).
/// This is the gate; a tree that pins nothing is held to the three states
/// at once by `register_check_states`. Then, a second net, every public
/// text (`public_texts`, cut by `public_text`): none says the old words for
/// the relay that has not run (`OLD_RELAY_SAID`) or what every build made
/// before a pin does (`BUILT_BEFORE_SAID`); once the archive key is pinned
/// none says a word of `NO_KEY_SAID`, once the log is none says one of
/// `NO_LOG_SAID`; each but inside a sentence listed as staying true in that
/// state, and each such sentence is still in each of its files.
pub fn sweep_public_texts(
    root: &Path,
    key: bool,
    log: bool,
    read: &dyn Fn(&str) -> String,
) -> Result<(), String> {
    let names = public_texts(root);
    let mut wrong = Vec::new();
    let registered = match register_in(read) {
        Ok(claims) => register_check(&claims, State::of(key, log)?, &claim_files(root), read),
        Err(e) => vec![format!("{REGISTER}: {e}")],
    };
    if !registered.is_empty() {
        wrong.push(register_failure(&registered));
    }
    let while_no_log: &[StaysTrue] = if log {
        &[]
    } else {
        KEY_STAYS_TRUE_WHILE_NO_LOG
    };
    let key_stays: Vec<StaysTrue> = KEY_STAYS_TRUE.iter().chain(while_no_log).copied().collect();
    for (files, sentence, _) in RELAY_STAYS_TRUE
        .iter()
        .chain(KEY_STAYS_TRUE)
        .chain(KEY_STAYS_TRUE_WHILE_NO_LOG)
        .chain(LOG_STAYS_TRUE)
    {
        for rel in *files {
            if !names.iter().any(|n| n == rel) {
                wrong.push(format!(
                    "{rel}: not a public text, and listed as holding {sentence:?}"
                ));
            }
        }
    }
    for rel in &names {
        let text = match public_text(rel, &read(rel)) {
            Ok(t) => flat(&t),
            Err(e) => {
                wrong.push(e);
                continue;
            }
        };
        for (due, said, stays, why) in [
            (true, OLD_RELAY_SAID, RELAY_STAYS_TRUE, RELAY_RAN),
            (true, BUILT_BEFORE_SAID, &[], BUILT_BEFORE),
            (
                key,
                NO_KEY_SAID,
                &key_stays[..],
                "the archive key is pinned",
            ),
            (
                log,
                NO_LOG_SAID,
                LOG_STAYS_TRUE,
                "the transparency log is pinned",
            ),
        ] {
            if due {
                wrong.extend(stale_words(rel, &text, said, stays, why));
            }
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

/// What the texts of the tree at `root` say of the release relay once it
/// has run. In a tree that pins the archive key and the log, as the relay
/// of 2026-12-07 did: docs/hardware-runs.md dates that run
/// (`RELEASE_RUN_ENTRY`), each text of `RELEASE_PIN_RAN_IN` says
/// `RELEASE_PIN_RAN`, and no public text (`public_texts`, cut by
/// `public_text`) says `NO_RELEASE_PIN_RAN`, nor, in a sentence that names
/// a release, that a relay has not run (`says_a_relay_has_not_run`). A
/// tree that pins less is not one that relay was built from: nothing is
/// held there. `read` reads a file of the tree by its relative path.
pub fn release_relay_ran(root: &Path, read: &dyn Fn(&str) -> String) -> Result<(), String> {
    let (key, log) = pins(read)?;
    if !(key && log) {
        return Ok(());
    }
    let mut wrong = Vec::new();
    if !read("docs/hardware-runs.md").contains(RELEASE_RUN_ENTRY) {
        wrong.push(format!(
            "docs/hardware-runs.md: no entry {:?} for the run of the release relay",
            RELEASE_RUN_ENTRY.trim_start()
        ));
    }
    for rel in RELEASE_PIN_RAN_IN {
        if !flat(&read(rel)).contains(RELEASE_PIN_RAN) {
            wrong.push(format!("{rel}: {RELEASE_PIN_RAN:?} is missing"));
        }
    }
    for rel in public_texts(root) {
        let text = match public_text(&rel, &read(&rel)) {
            Ok(t) => flat(&t),
            Err(e) => {
                wrong.push(e);
                continue;
            }
        };
        for s in sentences(&text) {
            if s.contains(NO_RELEASE_PIN_RAN)
                || (s.contains("release") && says_a_relay_has_not_run(s))
            {
                wrong.push(format!(
                    "{rel}: {RELEASE_PIN_RAN} (docs/hardware-runs.md), and it says a relay \
                     has not run: \"{s}\""
                ));
            }
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

/// The texts the binaries a pin changes print, each by the source file and
/// the item that holds it: the `--help` of the relay, of x0ne-engine-tlog,
/// of x0ne-engine and of its `cloud` command; what `cloud status --limits`
/// prints, its own list and the relay's; the SDK's, shown with its verdicts.
pub const PRINTED: &[(&str, &str)] = &[
    ("x0ne-infer/src/bin/proxy.rs", "const USAGE: &str ="),
    ("x0ne-infer/src/bin/tlog.rs", "const USAGE: &str ="),
    ("x0ne-infer/src/bin/engine.rs", "const USAGE: &str ="),
    ("x0ne-engine-cloud/src/cli.rs", "pub const USAGE: &str ="),
    ("x0ne-engine-cloud/src/up.rs", "pub const LIMITS: &[&str] ="),
    (
        "x0ne-infer/src/remote_verify.rs",
        "pub const LIMITATIONS: &[&str] =",
    ),
    ("x0ne-sdk/src/lib.rs", "pub const LIMITATIONS: &[&str] ="),
];

/// The public text of the file `rel`, whose content is `file`: what its
/// item prints for a source file of `PRINTED`, else the whole file.
pub fn public_text(rel: &str, file: &str) -> Result<String, String> {
    match PRINTED.iter().find(|(r, _)| *r == rel) {
        Some((_, item)) => rust_strings(file, item).map_err(|e| format!("{rel}: {e}")),
        None => Ok(file.to_string()),
    }
}

/// The string literals of the one item of the Rust source `src` that starts
/// with `item`, up to the `;` that ends it, each as the program holds it,
/// one per line. Plain literals only, with the escapes these texts use.
fn rust_strings(src: &str, item: &str) -> Result<String, String> {
    rust_literals(src, item).map(|l| l.join("\n"))
}

/// The string literals of `rust_strings`, one by one.
fn rust_literals(src: &str, item: &str) -> Result<Vec<String>, String> {
    let mut found = src.match_indices(item);
    let (Some((start, _)), None) = (found.next(), found.next()) else {
        return Err(format!("not one {item:?}"));
    };
    let mut chars = src[start + item.len()..].chars();
    let mut out = Vec::new();
    let mut lit: Option<String> = None;
    while let Some(c) = chars.next() {
        let Some(s) = lit.as_mut() else {
            match c {
                '"' => lit = Some(String::new()),
                ';' => return Ok(out),
                '/' if chars.as_str().starts_with('/') => {
                    let rest = chars.as_str();
                    chars = rest[rest.find('\n').unwrap_or(rest.len())..].chars();
                }
                _ => {}
            }
            continue;
        };
        match c {
            '"' => out.push(lit.take().unwrap_or_default()),
            '\\' => match chars.next() {
                // A line continuation: the newline and the next line's
                // leading whitespace are not in the string.
                Some('\n') => chars = chars.as_str().trim_start().chars(),
                Some('n') => s.push('\n'),
                Some('t') => s.push('\t'),
                Some(e @ ('"' | '\\' | '\'')) => s.push(e),
                other => return Err(format!("{item:?}: an escape \\{other:?} not read here")),
            },
            _ => s.push(c),
        }
    }
    Err(format!("{item:?}: no end"))
}

/// The public texts of the tree at `root`, by their relative paths: every
/// Markdown file, bench/results and the crates' READMEs and docs included,
/// but CHANGELOG.md, whose released entries are history (a pin adds an
/// entry); the feature list and the script that writes its headnote; and
/// the source files of the texts the binaries print (`PRINTED`).
pub fn public_texts(root: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|e| e.expect("entry").path())
            .collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            if p.is_dir() {
                // Build outputs, vendored code and hidden directories hold
                // no text of the tree; .github does.
                let skip = matches!(&*name, "target" | "out" | "vendor" | "node_modules")
                    || (name.starts_with('.') && name != ".github");
                if !skip {
                    walk(root, &p, out);
                }
            } else if p.extension().is_some_and(|x| x == "md") && name != "CHANGELOG.md" {
                let rel = p.strip_prefix(root).expect("under the root");
                out.push(rel.to_string_lossy().into_owned());
            }
        }
    }
    let mut texts = vec!["FEATURES.toml".to_string(), "ci/features.py".to_string()];
    walk(root, root, &mut texts);
    texts.extend(PRINTED.iter().map(|(rel, _)| (*rel).to_string()));
    texts
}

/// The claim register: the units (`claim_units`) of the texts it reads
/// (`claim_files`) that name a pin (`is_claim`) or that a pin writes or
/// takes out, each with the files that hold it, the states of the tree it
/// is in, and why it is true in each of them (`register`). This file says
/// the format and names the parts (`register_in`), one for each text, which
/// hold the entries.
pub const REGISTER: &str = "x0ne-infer/tests/claim_register.txt";

/// The directory of the parts of the claim register: the entries of the
/// text `<file>` are in `<file>.txt` under it (`register_part`).
pub const REGISTER_PARTS: &str = "x0ne-infer/tests/claim_register";

/// The part of the claim register that holds the entries of the text
/// `rel`: those whose `== <file> ...` line names `rel` first.
pub fn register_part(rel: &str) -> String {
    format!("{REGISTER_PARTS}/{rel}.txt")
}

/// The command that prints a stub entry for each unit the register misses:
/// in the three states on a tree that pins nothing, and in its own state on
/// a pinned tree, which cannot be unpinned.
pub const REGISTER_STUBS: &str = "cargo test -p x0ne-infer --test pin_transparency_log \
                                  the_register_lists_every_unit_in_the_three_states";

/// How to mend the register, said under each of its failures.
pub fn register_help() -> String {
    format!(
        "The claim register is {REGISTER}, which names its parts: the entries of a text are in \
         {REGISTER_PARTS}/<file>.txt, a part the register names in a line \"++ <part>\". An \
         entry is a line \"-- <states>: <why>\", its states among none, key and key+log, its why \
         the code or the record that makes the unit true in each of them, then the unit on the \
         next line, flattened as printed here, in the case of its text, the values a pin wrote \
         in it (fingerprint, log origin, pin date...) as placeholders; a line \
         \"== <file> <file> ...\" names the files of the entries under it, the text of the part \
         first. `{REGISTER_STUBS}` (in the image of make ci) prints a stub entry for each unit \
         missing, with its states (on a pinned tree, its own state alone) and the why TODO, \
         which fails until it is a reason."
    )
}

/// The lines `wrong` of a failure of the register, then `register_help`.
pub fn register_failure(wrong: &[String]) -> String {
    format!("{}\n{}", wrong.join("\n"), register_help())
}

/// The states of a tree at the ceremony, as the claim register names them:
/// nothing pinned ("none"), the archive key alone ("key"), the key and then
/// the log ("key+log"). The log alone is refused: the key comes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Unpinned,
    Key,
    KeyAndLog,
}

impl State {
    pub const ALL: [State; 3] = [State::Unpinned, State::Key, State::KeyAndLog];

    /// The state of a tree that pins the archive key (`key`) and the log
    /// (`log`).
    pub fn of(key: bool, log: bool) -> Result<State, String> {
        match (key, log) {
            (false, false) => Ok(State::Unpinned),
            (true, false) => Ok(State::Key),
            (true, true) => Ok(State::KeyAndLog),
            (false, true) => {
                Err("a log pinned without the archive key: not a state of the ceremony".into())
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            State::Unpinned => "none",
            State::Key => "key",
            State::KeyAndLog => "key+log",
        }
    }
}

/// The names of `states`, in the order of the ceremony.
fn state_names(states: &[State]) -> String {
    State::ALL
        .iter()
        .filter(|s| states.contains(s))
        .map(|s| s.name())
        .collect::<Vec<_>>()
        .join(" ")
}

/// An entry of the claim register: a unit (`claim_units`), flattened, the
/// files that hold it, the states it is in and true in, and why, naming
/// the code or the record that makes it true in each. `shown` is the unit
/// as the register writes it, in the case of its text (`flat_cased`), and
/// `unit` the same in lower case, which every comparison reads; `line`
/// tells the entries apart and `at` says where the entry starts, to a
/// reader ("line 12", after the name of its part when the register is read
/// from its parts).
#[derive(Debug)]
pub struct Claim {
    pub files: Vec<String>,
    pub states: Vec<State>,
    pub why: String,
    pub unit: String,
    pub shown: String,
    pub line: usize,
    pub at: String,
}

/// The entries of the claim register `text`. `== <file> <file> ...` names
/// the files of the entries that follow; `-- <states>: <why>` starts an
/// entry (states among none, key and key+log, the why not empty), and the
/// next line is its unit, flattened, whatever it starts with (a heading
/// starts with `#`). Elsewhere, lines starting with `#` and empty lines are
/// left out. A unit is flattened (single spaces; its case is that of its
/// text, and it is read in lower case) and listed once for each of its
/// files; a why that starts with TODO is a stub, not a reason; a unit that
/// names no pin is listed only for the states a pin leaves it in, never for
/// all three (no pin writes it then).
pub fn register(text: &str) -> Result<Vec<Claim>, String> {
    let (out, mut wrong) = register_entries(text);
    wrong.extend(register_rules(&out));
    if wrong.is_empty() {
        Ok(out)
    } else {
        Err(wrong.join("\n"))
    }
}

/// The claim register read from its parts, each read by `read`: the file
/// `REGISTER` holds no entry, it names each part in a line `++ <part>`, a
/// path under `REGISTER_PARTS` relative to the directory of `REGISTER`,
/// once. A part holds entries as `register` reads them, and each of its
/// `== <file> ...` lines names first the text the part is named for
/// (`register_part`), so the entries of a text are found by its name. The
/// rules of `register` hold over all the parts together.
pub fn register_in(read: &dyn Fn(&str) -> String) -> Result<Vec<Claim>, String> {
    let mut out: Vec<Claim> = Vec::new();
    let mut wrong = Vec::new();
    let mut parts: Vec<String> = Vec::new();
    for (i, line) in read(REGISTER).lines().enumerate() {
        let n = i + 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let part = line
            .strip_prefix("++ ")
            .map(|p| format!("x0ne-infer/tests/{p}"))
            .filter(|p| {
                p.strip_prefix(REGISTER_PARTS)
                    .and_then(|r| r.strip_suffix(".txt"))
                    .is_some_and(|r| r.starts_with('/') && !r.split('/').any(|c| c == ".."))
            });
        match part {
            Some(p) if parts.contains(&p) => wrong.push(format!("line {n}: {p} is named twice")),
            Some(p) => parts.push(p),
            None => wrong.push(format!(
                "line {n}: \"++ claim_register/<file>.txt\" expected, the entries are in the parts"
            )),
        }
    }
    let mut lines = 0;
    for part in &parts {
        let text = read(part);
        let (mut claims, errors) = register_entries(&text);
        wrong.extend(errors.iter().map(|e| format!("{part}: {e}")));
        for c in &mut claims {
            if c.files.first().map(|f| register_part(f)) != Some(part.clone()) {
                wrong.push(format!(
                    "{part}: line {}: an entry of {}, whose part is not this one",
                    c.line,
                    c.files.first().map_or("no file", |f| f.as_str())
                ));
            }
            c.at = format!("{part} line {}", c.line);
            c.line += lines;
        }
        lines += text.lines().count();
        out.extend(claims);
    }
    wrong.extend(register_rules(&out));
    if wrong.is_empty() {
        Ok(out)
    } else {
        Err(wrong.join("\n"))
    }
}

/// The entries of the text `text` of the register, as its lines say them,
/// and each line that is no part of an entry, as a line of a message.
fn register_entries(text: &str) -> (Vec<Claim>, Vec<String>) {
    let mut out: Vec<Claim> = Vec::new();
    let mut wrong = Vec::new();
    let mut files: Vec<String> = Vec::new();
    let mut entry: Option<(Vec<State>, String, usize)> = None;
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        if let Some((states, why, at)) = entry.take() {
            if line.is_empty() {
                wrong.push(format!("line {n}: the entry before has no unit"));
                continue;
            }
            if files.is_empty() {
                wrong.push(format!("line {n}: an entry before any \"== <file>\""));
            }
            out.push(Claim {
                files: files.clone(),
                states,
                why,
                unit: line.to_lowercase(),
                shown: line.to_string(),
                line: at,
                at: format!("line {at}"),
            });
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("== ") {
            files = rest.split_whitespace().map(String::from).collect();
            continue;
        }
        if let Some(rest) = line.strip_prefix("-- ") {
            let Some((names, why)) = rest.split_once(": ") else {
                wrong.push(format!("line {n}: \"-- <states>: <why>\" expected"));
                continue;
            };
            let mut states = Vec::new();
            for name in names.split_whitespace() {
                match State::ALL.iter().find(|s| s.name() == name) {
                    Some(s) if !states.contains(s) => states.push(*s),
                    _ => wrong.push(format!("line {n}: {name:?} is not a state, or twice")),
                }
            }
            if states.is_empty() || why.trim().is_empty() {
                wrong.push(format!("line {n}: an entry names its states and why"));
            }
            entry = Some((states, why.trim().to_string(), n));
            continue;
        }
        wrong.push(format!("line {n}: a unit outside an entry: {line:?}"));
    }
    if entry.is_some() {
        wrong.push("the last entry has no unit".into());
    }
    (out, wrong)
}

/// What the entries `out` of the register break of its rules (`register`),
/// each as a line of a message.
fn register_rules(out: &[Claim]) -> Vec<String> {
    let mut wrong = Vec::new();
    for (i, c) in out.iter().enumerate() {
        let u = &c.unit;
        if c.shown != c.shown.split_whitespace().collect::<Vec<_>>().join(" ") {
            wrong.push(format!("{}: not flattened: {:?}", c.at, c.shown));
        }
        if c.why.starts_with("TODO") {
            wrong.push(format!(
                "{}: a stub entry, its why still TODO: write the code or the record that \
                 makes the unit true in {}",
                c.at,
                state_names(&c.states)
            ));
        }
        if c.states.len() == State::ALL.len() && !is_claim(u) {
            wrong.push(format!(
                "{}: a unit that names no pin, listed for every state: no pin writes it, \
                 so it is no entry: {u:?}",
                c.at
            ));
        }
        for rel in &c.files {
            if out[..i]
                .iter()
                .any(|o| o.unit == *u && o.files.contains(rel))
            {
                wrong.push(format!("{}: listed twice for {rel}: {u:?}", c.at));
            }
        }
    }
    wrong
}

/// The stems a unit is read for (`is_claim`), without a subject: a word
/// that starts with one, alone or after "un", "co" or "re" ("pinning",
/// "refused", "admitted", "signature", "unsigned", "cosigned",
/// "witnesses", "ceremony", "rejects", "embedded").
pub const CLAIM_STEMS: &[&str] = &[
    "pin", "refus", "admit", "sign", "witness", "ceremon", "reject", "embed",
];

/// The identifiers of the pins a unit is read for (`is_claim`), as `flat`
/// leaves them: the relay's messages `NO_KEY` and `NO_LOG`, each a word, and
/// the pins' `RELEASE`. `flat` writes text in lower case, so `RELEASE`
/// alone is the word "release", which most texts say of a build; it is read
/// in the forms only an identifier takes: after `::`, or before "is none"
/// or "is some".
pub const CLAIM_IDENTS: &[&str] = &[
    "no_key",
    "no_log",
    "::release",
    "release is none",
    "release is some",
];

/// The prefixes a stem of `CLAIM_STEMS` is read after.
const CLAIM_PREFIXES: &[&str] = &["un", "co", "re"];

/// Two words in a row, the second read as a stem ("test keys", "archive
/// keyring", "transparency logs").
pub const CLAIM_PHRASES: &[&str] = &[
    "archive key",
    "release key",
    "test key",
    "transparency log",
    "real hardware",
];

/// The exit codes of an unusable reference (89), of a relay `up` refuses
/// (95), of no or a wrong archive key (99) and of no or a wrong log proof
/// (100), as words: a number followed by `%`, part of a decimal or a
/// grouped number, or followed by a unit ("100 ms") is not one. A number
/// spelled out ("ninety-nine") is a word of no code: a unit that says one
/// is read only by its other words.
pub const CLAIM_CODES: &[&str] = &["89", "95", "99", "100"];

/// The units after which a number of `CLAIM_CODES` is a quantity.
const CLAIM_UNITS: &[&str] = &[
    "ms", "s", "b", "kb", "mb", "gb", "tb", "kib", "mib", "gib", "tib", "bytes",
];

/// The byte spans of the words of `text`: runs of letters and digits (`_`
/// and `-` part words: `archive_key` holds "archive" and "key").
fn word_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut from = None;
    for (i, c) in text.char_indices() {
        match (c.is_alphanumeric(), from) {
            (true, None) => from = Some(i),
            (false, Some(f)) => {
                spans.push((f, i));
                from = None;
            }
            _ => {}
        }
    }
    if let Some(f) = from {
        spans.push((f, text.len()));
    }
    spans
}

/// Whether the flattened `unit` names a pin: a word of one of
/// `CLAIM_STEMS`, an identifier of `CLAIM_IDENTS`, a phrase of
/// `CLAIM_PHRASES`, or a code of `CLAIM_CODES`. Recall over precision: a
/// unit that says "sign" for something else is listed too, and the register
/// says why it is true.
pub fn is_claim(unit: &str) -> bool {
    let ident = CLAIM_IDENTS.iter().any(|id| {
        unit.match_indices(id).any(|(at, _)| {
            let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
            (id.starts_with(':') || !word(unit[..at].chars().next_back()))
                && !word(unit[at + id.len()..].chars().next())
        })
    });
    if ident {
        return true;
    }
    let spans = word_spans(unit);
    let words: Vec<&str> = spans.iter().map(|&(f, t)| &unit[f..t]).collect();
    let stem = |w: &str| {
        CLAIM_STEMS.iter().any(|s| {
            w.starts_with(s)
                || CLAIM_PREFIXES
                    .iter()
                    .any(|p| w.strip_prefix(p).is_some_and(|r| r.starts_with(s)))
        })
    };
    if words.iter().any(|w| stem(w)) {
        return true;
    }
    let phrase = CLAIM_PHRASES.iter().any(|p| {
        let (a, b) = p.split_once(' ').unwrap_or((p, ""));
        words.windows(2).any(|w| w[0] == a && w[1].starts_with(b))
    });
    if phrase {
        return true;
    }
    spans.iter().enumerate().any(|(k, &(f, t))| {
        let mut before = unit[..f].chars().rev();
        let mut after = unit[t..].chars();
        let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
        let (b1, b2) = (before.next(), before.next());
        let (a1, a2) = (after.next(), after.next());
        let number = (matches!(b1, Some('.' | ',')) && digit(b2))
            || (matches!(a1, Some('.' | ',')) && digit(a2))
            || a1 == Some('%');
        CLAIM_CODES.contains(&words[k])
            && !number
            && !words.get(k + 1).is_some_and(|w| CLAIM_UNITS.contains(w))
    })
}

/// A block of a Markdown text (`md_units`).
enum Md {
    Para(Vec<String>),
    Heading(String),
    /// Each item: the indices of the items it is nested in, and its lines.
    List(Vec<(Vec<usize>, Vec<String>)>),
    /// The header row and the other rows, the separator row left out.
    Table(String, Vec<String>),
    Code(Vec<String>),
}

/// The block a line can still join.
#[derive(Clone, Copy, PartialEq)]
enum Open {
    None,
    Para,
    List,
    Table,
}

/// A list marker: a bullet, or the number of an ordered item.
#[derive(Clone, Copy, PartialEq)]
enum Marker {
    Bullet,
    Number(u32),
}

/// The list marker `t` starts with.
fn list_marker(t: &str) -> Option<Marker> {
    if ["- ", "* ", "+ "].iter().any(|m| t.starts_with(m)) || matches!(t, "-" | "*" | "+") {
        return Some(Marker::Bullet);
    }
    let digits = t.bytes().take_while(u8::is_ascii_digit).count();
    let rest = &t[digits..];
    let marked = rest.starts_with(". ") || rest.starts_with(") ") || rest == "." || rest == ")";
    if (1..=9).contains(&digits) && marked {
        return t[..digits].parse().ok().map(Marker::Number);
    }
    None
}

/// The blocks of a Markdown text, as CommonMark cuts them: a fenced block;
/// a heading (`#` or underlined); a table, its rows starting with `|`; a
/// list, its items by their markers and indent, each with the lines that
/// continue it (an empty line then an unindented line ends the list); a
/// paragraph, which a bullet item or an item numbered 1 interrupts, and no
/// other number. Blockquote markers are not text; a thematic break ends the
/// block before it.
fn md_parse(text: &str) -> Vec<Md> {
    let mut blocks: Vec<Md> = Vec::new();
    let mut open = Open::None;
    let mut blank = false;
    let mut fence: Option<(char, usize, Vec<String>)> = None;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for raw in text.split('\n') {
        let mut line = raw;
        while let Some(rest) = line.trim_start().strip_prefix('>') {
            line = rest.strip_prefix(' ').unwrap_or(rest);
        }
        let t = line.trim();
        let indent = line.len() - line.trim_start().len();
        if let Some((c, n, lines)) = fence.as_mut() {
            let run = t.chars().take_while(|x| x == c).count();
            if run >= *n && t[run..].trim().is_empty() {
                blocks.push(Md::Code(std::mem::take(lines)));
                fence = None;
            } else {
                lines.push(t.to_string());
            }
            continue;
        }
        if t.is_empty() {
            if open != Open::List {
                open = Open::None;
            }
            blank = true;
            continue;
        }
        if let Some(c) = t.chars().next().filter(|c| matches!(c, '`' | '~')) {
            let run = t.chars().take_while(|x| *x == c).count();
            if run >= 3 {
                fence = Some((c, run, Vec::new()));
                open = Open::None;
                blank = false;
                continue;
            }
        }
        let rule = |c: char| t.len() >= 3 && t.chars().all(|x| x == c);
        if open == Open::Para && (rule('=') || rule('-')) {
            if let Some(Md::Para(lines)) = blocks.pop() {
                blocks.push(Md::Heading(lines.join("\n")));
            }
            open = Open::None;
            continue;
        }
        if rule('-') || rule('*') || rule('_') {
            open = Open::None;
            blank = false;
            continue;
        }
        let hashes = t.bytes().take_while(|b| *b == b'#').count();
        if (1..=6).contains(&hashes) && (t.len() == hashes || t[hashes..].starts_with(' ')) {
            blocks.push(Md::Heading(t.to_string()));
            open = Open::None;
            blank = false;
            continue;
        }
        if t.starts_with('|') {
            if open == Open::Table {
                let separator =
                    t.contains('-') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '));
                if let (false, Some(Md::Table(_, rows))) = (separator, blocks.last_mut()) {
                    rows.push(t.to_string());
                }
            } else {
                blocks.push(Md::Table(t.to_string(), Vec::new()));
                open = Open::Table;
            }
            blank = false;
            continue;
        }
        let item = match (open, list_marker(t)) {
            (_, None) => false,
            (Open::Para, Some(m)) => matches!(m, Marker::Bullet | Marker::Number(1)),
            (_, Some(_)) => true,
        };
        if item {
            if let (Open::List, Some(Md::List(items))) = (open, blocks.last_mut()) {
                while stack.last().is_some_and(|&(i, _)| i >= indent) {
                    stack.pop();
                }
                let up = stack.iter().map(|&(_, k)| k).collect();
                stack.push((indent, items.len()));
                items.push((up, vec![t.to_string()]));
            } else {
                blocks.push(Md::List(vec![(Vec::new(), vec![t.to_string()])]));
                stack = vec![(indent, 0)];
                open = Open::List;
            }
            blank = false;
            continue;
        }
        match (open, blocks.last_mut()) {
            (Open::List, Some(Md::List(items))) if !blank || indent >= 2 => {
                // After an empty line, an indented line continues the
                // deepest item whose marker is left of it; else the last.
                if blank {
                    while stack.len() > 1 && stack.last().is_some_and(|&(i, _)| i >= indent) {
                        stack.pop();
                    }
                }
                let at = stack.last().map_or(items.len() - 1, |&(_, k)| k);
                items[at].1.push(t.to_string());
            }
            (Open::Para, Some(Md::Para(lines))) => lines.push(t.to_string()),
            _ => {
                blocks.push(Md::Para(vec![t.to_string()]));
                open = Open::Para;
            }
        }
        blank = false;
    }
    if let Some((_, _, lines)) = fence {
        blocks.push(Md::Code(lines));
    }
    blocks
}

/// The units of a Markdown text, each a block read whole, so that nothing
/// in a block is cut from the rest of it: a paragraph; a list item read
/// with the paragraph that introduces its list (the block right before it)
/// and with the items it is nested in; a table row read with the header
/// row (a table of one row, that row); a heading read with the first unit
/// of the block under it; a fenced block.
pub fn md_units(text: &str) -> Vec<String> {
    fn item(items: &[(Vec<usize>, Vec<String>)], k: usize) -> String {
        let (up, lines) = &items[k];
        up.iter()
            .map(|&j| items[j].1.join("\n"))
            .chain([lines.join("\n")])
            .collect::<Vec<_>>()
            .join("\n")
    }
    fn first(b: &Md) -> String {
        match b {
            Md::Para(l) | Md::Code(l) => l.join("\n"),
            Md::Heading(h) => h.clone(),
            Md::List(items) => item(items, 0),
            Md::Table(h, rows) => rows.first().map_or(h.clone(), |r| format!("{h}\n{r}")),
        }
    }
    let blocks = md_parse(text);
    let mut units = Vec::new();
    for (k, b) in blocks.iter().enumerate() {
        match b {
            Md::Para(l) | Md::Code(l) => units.push(l.join("\n")),
            Md::Heading(h) => units.push(match blocks.get(k + 1) {
                Some(Md::Heading(_)) | None => h.clone(),
                Some(next) => format!("{h}\n{}", first(next)),
            }),
            Md::List(items) => {
                let intro = match k.checked_sub(1).map(|j| &blocks[j]) {
                    Some(Md::Para(l)) => Some(l.join("\n")),
                    _ => None,
                };
                for i in 0..items.len() {
                    let body = item(items, i);
                    units.push(match &intro {
                        Some(p) => format!("{p}\n{body}"),
                        None => body,
                    });
                }
            }
            Md::Table(h, rows) => {
                if rows.is_empty() {
                    units.push(h.clone());
                }
                units.extend(rows.iter().map(|r| format!("{h}\n{r}")));
            }
        }
    }
    units
}

/// A token of Rust source, as far as the register reads it.
#[derive(Clone, Debug, PartialEq)]
enum Tok {
    /// The text of a doc comment (`///`, `//!`, `/** */`, `/*! */`).
    Doc(String),
    /// A string literal (plain, raw, byte or C), as the program holds it.
    Str(String),
    Ident(String),
    Punct(char),
    /// A number, a char or byte literal, a lifetime.
    Other,
}

/// The string literal of `src` whose text starts at `start` (just past its
/// quote), unescaped, and the byte just past its closing quote.
fn rust_string(src: &str, start: usize) -> Result<(String, usize), String> {
    let mut out = String::new();
    let mut rest = &src[start..];
    loop {
        let mut chars = rest.chars();
        let Some(c) = chars.next() else {
            return Err("a string with no end".into());
        };
        match c {
            '"' => return Ok((out, src.len() - chars.as_str().len())),
            '\\' => {
                let e = chars.next().ok_or("a string with no end")?;
                match e {
                    // A line continuation: the newline and the whitespace
                    // after it are not in the string.
                    '\n' | '\r' => chars = chars.as_str().trim_start().chars(),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '0' => out.push('\0'),
                    '\\' | '"' | '\'' => out.push(e),
                    'x' => {
                        let hex: String = chars.by_ref().take(2).collect();
                        let v = u8::from_str_radix(&hex, 16).map_err(|_| format!("\\x{hex}"))?;
                        out.push(char::from(v));
                    }
                    'u' => {
                        let body = chars.as_str();
                        let end = body.find('}').ok_or("\\u with no end")?;
                        let v = u32::from_str_radix(body[..end].trim_start_matches('{'), 16)
                            .ok()
                            .and_then(char::from_u32)
                            .ok_or("\\u not a char")?;
                        out.push(v);
                        chars = body[end + 1..].chars();
                    }
                    other => return Err(format!("an escape \\{other} not read here")),
                }
            }
            _ => out.push(c),
        }
        rest = chars.as_str();
    }
}

/// The tokens of the Rust source `src`: doc comments, string literals,
/// identifiers and punctuation; other comments are left out.
fn rust_tokens(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if b[i..].starts_with(b"//") {
            let end = b[i..]
                .iter()
                .position(|&x| x == b'\n')
                .map_or(b.len(), |p| i + p);
            let line = &src[i..end];
            if (line.starts_with("///") && !line.starts_with("////")) || line.starts_with("//!") {
                out.push(Tok::Doc(line[3..].to_string()));
            }
            i = end;
        } else if b[i..].starts_with(b"/*") {
            let (mut depth, mut j) = (0usize, i);
            while j < b.len() {
                if b[j..].starts_with(b"/*") {
                    (depth, j) = (depth + 1, j + 2);
                } else if b[j..].starts_with(b"*/") {
                    (depth, j) = (depth - 1, j + 2);
                    if depth == 0 {
                        break;
                    }
                } else {
                    j += 1;
                }
            }
            if depth != 0 {
                return Err("a block comment with no end".into());
            }
            let body = &src[i..j];
            let outer = body.starts_with("/**") && !body.starts_with("/***") && body != "/**/";
            if outer || body.starts_with("/*!") {
                out.push(Tok::Doc(body[3..body.len() - 2].to_string()));
            }
            i = j;
        } else if c == b'"' {
            let (s, end) = rust_string(src, i + 1)?;
            out.push(Tok::Str(s));
            i = end;
        } else if c == b'\'' {
            // A char literal, else a lifetime (its quote; its name follows).
            if b.get(i + 1) == Some(&b'\\') {
                let j = (i + 3).min(b.len());
                i = b[j..]
                    .iter()
                    .position(|&x| x == b'\'')
                    .map(|p| j + p + 1)
                    .ok_or("a char literal with no end")?;
            } else {
                let len = src[i + 1..].chars().next().map_or(0, char::len_utf8);
                i += if len > 0 && b.get(i + 1 + len) == Some(&b'\'') {
                    2 + len
                } else {
                    1
                };
            }
            out.push(Tok::Other);
        } else if ident(c) {
            let start = i;
            while i < b.len() && ident(b[i]) {
                i += 1;
            }
            let word = &src[start..i];
            if matches!(word, "r" | "br" | "cr") {
                let hashes = b[i..].iter().take_while(|&&x| x == b'#').count();
                if b.get(i + hashes) == Some(&b'"') {
                    let body = i + hashes + 1;
                    let close: String = std::iter::once('"')
                        .chain(std::iter::repeat_n('#', hashes))
                        .collect();
                    let end = src[body..].find(&close).ok_or("a raw string with no end")?;
                    out.push(Tok::Str(src[body..body + end].to_string()));
                    i = body + end + close.len();
                    continue;
                }
            }
            if matches!(word, "b" | "c") && b.get(i) == Some(&b'"') {
                let (s, end) = rust_string(src, i + 1)?;
                out.push(Tok::Str(s));
                i = end;
                continue;
            }
            out.push(if c.is_ascii_digit() {
                Tok::Other
            } else {
                Tok::Ident(word.to_string())
            });
        } else {
            out.push(Tok::Punct(char::from(c)));
            i += 1;
        }
    }
    Ok(out)
}

/// The index of the bracket that closes the one at `open`.
fn tok_close(toks: &[Tok], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (j, t) in toks.iter().enumerate().skip(open) {
        match t {
            Tok::Punct('(' | '[' | '{') => depth += 1,
            Tok::Punct(')' | ']' | '}') => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(j);
                }
            }
            _ => {}
        }
    }
    None
}

/// The index just past the item that starts at `from`: its `;`, or the
/// brace that closes its body.
fn tok_item_end(toks: &[Tok], from: usize) -> usize {
    let mut depth = 0usize;
    for (j, t) in toks.iter().enumerate().skip(from) {
        match t {
            Tok::Punct('(' | '[') => depth += 1,
            Tok::Punct(')' | ']') => depth = depth.saturating_sub(1),
            Tok::Punct(';') if depth == 0 => return j + 1,
            Tok::Punct('{') if depth == 0 => {
                return tok_close(toks, j).map_or(toks.len(), |c| c + 1)
            }
            _ => {}
        }
    }
    toks.len()
}

/// `toks` as code without spaces, as an attribute is compared.
fn tok_text(toks: &[Tok]) -> String {
    toks.iter()
        .map(|t| match t {
            Tok::Ident(s) => s.clone(),
            Tok::Punct(c) => c.to_string(),
            Tok::Str(s) => format!("{s:?}"),
            Tok::Doc(_) | Tok::Other => String::new(),
        })
        .collect()
}

/// What the register reads of a Rust source: each doc comment block whole,
/// in any form (`///` and `//!` lines, `/** */` and `/*! */` blocks,
/// `#[doc = "..."]` attributes, merged across the attributes and plain
/// comments between them); each string literal, but those of a macro that
/// reads a file or the environment (`include_str!`, `env!`); for each, whether
/// it is in a test item (`#[cfg(test)]`, `#[test]`), which no user sees.
struct RustText {
    docs: Vec<(String, bool)>,
    literals: Vec<(String, bool)>,
}

fn rust_text(src: &str) -> Result<RustText, String> {
    let toks = rust_tokens(src)?;
    let mut docs = Vec::new();
    let mut literals = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut cur_test = false;
    let mut test_until = 0usize;
    let mut k = 0;
    while k < toks.len() {
        let in_test = k < test_until;
        if let Tok::Doc(d) = &toks[k] {
            cur.push(d.clone());
            cur_test |= in_test;
            k += 1;
            continue;
        }
        if toks[k] == Tok::Punct('#') {
            let open = if toks.get(k + 1) == Some(&Tok::Punct('!')) {
                k + 2
            } else {
                k + 1
            };
            if toks.get(open) == Some(&Tok::Punct('[')) {
                let close = tok_close(&toks, open).ok_or("an attribute with no end")?;
                let inner = &toks[open + 1..close];
                if let [Tok::Ident(d), Tok::Punct('='), Tok::Str(s)] = inner {
                    if d == "doc" {
                        cur.push(s.clone());
                        cur_test |= in_test;
                        k = close + 1;
                        continue;
                    }
                }
                let text = tok_text(inner);
                if text == "cfg(test)" || text.starts_with("cfg(all(test,") || text == "test" {
                    if !in_test {
                        test_until = tok_item_end(&toks, close + 1);
                    }
                    cur_test = true;
                } else if !["cfg", "path", "doc"].iter().any(|a| text.starts_with(a)) {
                    for t in inner {
                        if let Tok::Str(s) = t {
                            literals.push((s.clone(), in_test));
                        }
                    }
                }
                k = close + 1;
                continue;
            }
        }
        if !cur.is_empty() {
            docs.push((cur.join("\n"), cur_test));
            cur.clear();
        }
        cur_test = false;
        if let Tok::Str(s) = &toks[k] {
            let reads = k >= 3
                && toks[k - 1] == Tok::Punct('(')
                && toks[k - 2] == Tok::Punct('!')
                && matches!(&toks[k - 3], Tok::Ident(m)
                    if ["include_str", "include_bytes", "include", "env", "option_env"]
                        .contains(&m.as_str()));
            if !reads {
                literals.push((s.clone(), in_test));
            }
        }
        k += 1;
    }
    if !cur.is_empty() {
        docs.push((cur.join("\n"), cur_test));
    }
    Ok(RustText { docs, literals })
}

/// The string literals of the one item of the Rust source `src` that starts
/// with the tokens of `item`, up to the `;` that ends it, each whole.
fn item_literals(src: &str, item: &str) -> Result<Vec<String>, String> {
    let toks = rust_tokens(src)?;
    let want = rust_tokens(item)?;
    let at: Vec<usize> = toks
        .windows(want.len())
        .enumerate()
        .filter(|(_, w)| *w == want.as_slice())
        .map(|(k, _)| k)
        .collect();
    let [k] = at[..] else {
        return Err(format!("not one {item:?}"));
    };
    let mut depth = 0usize;
    let mut out = Vec::new();
    for t in &toks[k + want.len()..] {
        match t {
            Tok::Str(s) => out.push(s.clone()),
            Tok::Punct('(' | '[' | '{') => depth += 1,
            Tok::Punct(')' | ']' | '}') => depth = depth.saturating_sub(1),
            Tok::Punct(';') if depth == 0 => return Ok(out),
            _ => {}
        }
    }
    Err(format!("{item:?}: no end"))
}

/// The messages the relay prints when its build pins no archive key or no
/// log, each a constant of a source of `CLAIM_DOCS`: the register reads
/// them as printed texts.
pub const CLAIM_MESSAGES: &[(&str, &str)] = &[
    ("x0ne-infer/src/archive_key.rs", "const NO_KEY: &str ="),
    ("x0ne-infer/src/transparency.rs", "const NO_LOG: &str ="),
];

/// The sources whose doc comments the register reads, beside every source
/// of x0ne-sdk: the archive key, the image reference and the log.
pub const CLAIM_DOCS: &[&str] = &[
    "x0ne-infer/src/archive_key.rs",
    "x0ne-infer/src/reference.rs",
    "x0ne-infer/src/transparency.rs",
];

/// The sources of `x0ne-engine cloud`: every string literal of their code
/// but their tests is read, being what it can print (its messages, errors,
/// help and limits), whatever prints it.
pub const CLAIM_PRINTS: &str = "x0ne-engine-cloud/src/";

/// What `x0ne-engine cloud` prints, recorded by its tests in color.
pub const CLAIM_GOLDEN: &str = "x0ne-engine-cloud/tests/golden/colors_forced.ansi";

/// The list a workspace added to the tree (LICENSING.md) may hold, beside
/// its steps of `make ci`: the paths, from the root, whose texts the claim
/// register does not read.
pub const NOT_READ: &str = "ci/claims-not-read.txt";

/// The paths of the tree at `root` whose texts the claim register does not
/// read: those a directory `<dir>` under the root lists in its
/// `<dir>/ci/claims-not-read.txt` (`NOT_READ`), one path a line, `#` a
/// comment. A list counts only when it names `<dir>` itself: it leaves
/// itself out with the rest, so a tree cannot hold the list without the
/// directory it is written for, and a list that keeps its own directory, or
/// a list anywhere else, takes nothing out of the register. In a tree
/// without such a list every text is read.
pub fn not_read(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .unwrap_or_else(|e| panic!("{}: {e}", root.display()))
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let Ok(list) = std::fs::read_to_string(dir.join(NOT_READ)) else {
            continue;
        };
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        let paths: Vec<String> = list
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| l.trim_end_matches('/').to_string())
            .collect();
        if paths.iter().any(|p| *p == name) {
            out.extend(paths);
        }
    }
    out
}

/// Whether `rel` is `p` or a path under it, for each of `removed`.
fn removed_by(removed: &[String], rel: &str) -> bool {
    removed.iter().any(|p| {
        rel == p
            || rel
                .strip_prefix(p.as_str())
                .is_some_and(|r| r.starts_with('/'))
    })
}

/// Whether the register reads a file at `rel` by its kind and place, as
/// `claim_files` lists them: a Markdown file, the feature list and the
/// script that writes its headnote, the golden output of the cloud client,
/// a source of `PRINTED`, of `CLAIM_DOCS`, of x0ne-sdk or of the cloud
/// client; none under a build output, vendored code or a hidden directory
/// but .github.
pub fn read_kind(rel: &str) -> bool {
    let p = Path::new(rel);
    let hidden = p.components().any(|c| {
        let s = c.as_os_str().to_string_lossy();
        matches!(&*s, "target" | "out" | "vendor" | "node_modules")
            || (s.starts_with('.') && s != ".github")
    });
    let rust = p.extension().is_some_and(|x| x == "rs")
        && (rel.starts_with("x0ne-sdk/src/") || rel.starts_with(CLAIM_PRINTS));
    !hidden
        && (p.extension().is_some_and(|x| x == "md")
            || ["FEATURES.toml", "ci/features.py", CLAIM_GOLDEN].contains(&rel)
            || CLAIM_DOCS.contains(&rel)
            || PRINTED.iter().any(|(r, _)| *r == rel)
            || rust)
}

/// The texts the claim register reads in the tree at `root`, those that are
/// there: the public texts (`public_texts`), CHANGELOG.md, what
/// `x0ne-engine cloud` prints (`CLAIM_GOLDEN`, every source of
/// `CLAIM_PRINTS`), the doc comments of `CLAIM_DOCS` and of every source of
/// x0ne-sdk; none under a path the tree lists as not read (`not_read`).
pub fn claim_files(root: &Path) -> Vec<String> {
    fn rust_sources(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = entries.map(|e| e.expect("entry").path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                rust_sources(root, &p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                let rel = p.strip_prefix(root).expect("under the root");
                out.push(rel.to_string_lossy().into_owned());
            }
        }
    }
    let mut names = public_texts(root);
    let mut more = vec!["CHANGELOG.md".to_string(), CLAIM_GOLDEN.to_string()];
    more.extend(CLAIM_DOCS.iter().map(|r| (*r).to_string()));
    rust_sources(root, &root.join("x0ne-sdk/src"), &mut more);
    rust_sources(root, &root.join(CLAIM_PRINTS), &mut more);
    for rel in more {
        if !names.contains(&rel) {
            names.push(rel);
        }
    }
    let removed = not_read(root);
    names.retain(|rel| root.join(rel).is_file() && !removed_by(&removed, rel));
    names
}

/// The keys of FEATURES.toml whose values are prose, the ones FEATURES.md
/// and the site show; the others are ids, levels, dates and versions.
const FEATURES_PROSE: &[&str] = &["title_en", "sentence_en", "figure", "proof", "limit"];

/// The units of the text `file` of `rel`, raw: each prose value of
/// FEATURES.toml (`FEATURES_PROSE`) whole; the headnote of ci/features.py,
/// the Unreleased part of CHANGELOG.md and every other Markdown file by
/// `md_units`; each paragraph of the golden output, its colors left out; of
/// a Rust source, each string literal of the item `PRINTED` or
/// `CLAIM_MESSAGES` names, every string literal of a source of
/// `CLAIM_PRINTS` but its tests, and the doc comment blocks of `CLAIM_DOCS`
/// and x0ne-sdk but their tests (`claim_test_docs`), each whole.
///
/// CHANGELOG.md is read down to its first released version: the Unreleased
/// part, dated entries included, is read in the present of each state, and
/// a released section is the record of that release, which no pin changes.
pub fn claim_texts(rel: &str, file: &str) -> Result<Vec<String>, String> {
    if rel == "FEATURES.toml" {
        return Ok(file
            .split('\n')
            .filter_map(|line| {
                let (key, rest) = line.split_once(" = \"")?;
                (FEATURES_PROSE.contains(&key) && rest.ends_with('"'))
                    .then(|| rest[..rest.len() - 1].to_string())
            })
            .collect());
    }
    if rel == "ci/features.py" {
        let at = file
            .find("\nHEADNOTE = (\n")
            .ok_or("ci/features.py: no HEADNOTE")?;
        let end = at
            + file[at..]
                .find("\n)\n")
                .ok_or("ci/features.py: HEADNOTE has no end")?;
        let body = &file[at..end];
        if body.contains('\\') {
            return Err("ci/features.py: an escape in HEADNOTE, not read here".into());
        }
        let text: String = body.split('"').skip(1).step_by(2).collect();
        return Ok(md_units(&text));
    }
    if rel == "CHANGELOG.md" {
        let at = file
            .find("\n## 0.")
            .ok_or("CHANGELOG.md: no released version")?;
        return Ok(md_units(&file[..at]));
    }
    if rel == CLAIM_GOLDEN {
        let mut plain = String::with_capacity(file.len());
        let mut rest = file;
        while let Some(at) = rest.find("\x1b[") {
            let code = &rest[at + 2..];
            let len = code
                .bytes()
                .take_while(|b| b.is_ascii_digit() || *b == b';')
                .count();
            if code[len..].starts_with('m') {
                plain.push_str(&rest[..at]);
                rest = &code[len + 1..];
            } else {
                plain.push_str(&rest[..at + 2]);
                rest = code;
            }
        }
        plain.push_str(rest);
        let mut units = Vec::new();
        let mut cur: Vec<&str> = Vec::new();
        for line in plain.split('\n') {
            if line.trim().is_empty() {
                if !cur.is_empty() {
                    units.push(cur.join("\n"));
                    cur.clear();
                }
            } else {
                cur.push(line);
            }
        }
        if !cur.is_empty() {
            units.push(cur.join("\n"));
        }
        return Ok(units);
    }
    if Path::new(rel).extension().is_some_and(|x| x == "md") {
        return Ok(md_units(file));
    }
    if Path::new(rel).extension().is_some_and(|x| x == "rs") {
        let text = rust_text(file).map_err(|e| format!("{rel}: {e}"))?;
        let mut units = Vec::new();
        if let Some((_, item)) = PRINTED.iter().find(|(r, _)| *r == rel) {
            units.extend(item_literals(file, item).map_err(|e| format!("{rel}: {e}"))?);
        }
        for (_, item) in CLAIM_MESSAGES.iter().filter(|(r, _)| *r == rel) {
            units.extend(item_literals(file, item).map_err(|e| format!("{rel}: {e}"))?);
        }
        if CLAIM_DOCS.contains(&rel) || rel.starts_with("x0ne-sdk/src/") {
            units.extend(text.docs.into_iter().filter(|(_, t)| !t).map(|(d, _)| d));
        }
        if rel.starts_with(CLAIM_PRINTS) {
            units.extend(
                text.literals
                    .into_iter()
                    .filter(|(_, t)| !t)
                    .map(|(s, _)| s),
            );
        }
        return Ok(units);
    }
    Err(format!("{rel}: a text of no kind the register reads"))
}

/// The units of the text `file` of `rel` (`claim_texts`), flattened, each
/// once, in the order they stand; an empty one is left out.
pub fn claim_units(rel: &str, file: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    for u in claim_texts(rel, file)? {
        let u = flat(&u);
        if !u.is_empty() && seen.insert(u.clone()) {
            out.push(u);
        }
    }
    Ok(out)
}

/// The doc comment blocks of the tests of `file`, a source `rel` of
/// `CLAIM_DOCS`, flattened, each once; none for another file. No user reads
/// them, but a reader of the source does: the register reads those a pin
/// writes or takes out (`register_check_states`), and holds each entry that
/// lists one to its state (`register_check`).
pub fn claim_test_docs(rel: &str, file: &str) -> Result<Vec<String>, String> {
    if !CLAIM_DOCS.contains(&rel) {
        return Ok(Vec::new());
    }
    let text = rust_text(file).map_err(|e| format!("{rel}: {e}"))?;
    let mut out: Vec<String> = Vec::new();
    for (d, test) in text.docs {
        let d = flat(&d);
        if test && !d.is_empty() && !out.contains(&d) {
            out.push(d);
        }
    }
    Ok(out)
}

/// Each unit of the text `file` of `rel` (`claim_units`, and the docs of
/// `claim_test_docs`) with the same unit in the case of its text
/// (`flat_cased`), as a stub of the register writes it: each case the text
/// writes it in, in the order of the text.
pub fn claim_cases(rel: &str, file: &str) -> Result<HashMap<String, Vec<String>>, String> {
    let mut raw = claim_texts(rel, file)?;
    if CLAIM_DOCS.contains(&rel) {
        let text = rust_text(file).map_err(|e| format!("{rel}: {e}"))?;
        raw.extend(text.docs.into_iter().filter(|(_, t)| *t).map(|(d, _)| d));
    }
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for u in raw {
        let cased = flat_cased(&u);
        let cases = out.entry(cased.to_lowercase()).or_default();
        if !cases.contains(&cased) {
            cases.push(cased);
        }
    }
    Ok(out)
}

/// The words after which a pin's date is the date of that pin, as the pin
/// scripts write it, after the values of `Ceremony` are replaced: a record
/// date said otherwise ("a TEST log from 2026-10-25", "the run of
/// 2026-10-25") stays as it is, even when it is the day of a pin.
const PIN_DATE_AFTER: &[&str] = &[
    "written on",
    "pinned on",
    "pinned since",
    "archive key since",
    "transparency log since",
    "<fingerprint> since",
    "<fingerprint>, since",
    "<log origin> since",
    "the pin of",
];

/// The values the pins of a tree wrote, read where they wrote them: the
/// archive key's primary fingerprint (`archive_key::RELEASE`), the log's
/// origin, log key, witnesses, quorum, maximum age and tiles
/// (`transparency::RELEASE`), and the date of each pin. A unit a pin wrote
/// is read with each replaced by a placeholder (`Ceremony::mask`), and the
/// register lists it so: an entry holds whatever values the ceremony pins,
/// not only those of the tests' fixture. A unit in every state, or in the
/// state that pins nothing, is read as it is: those dates are records.
#[derive(Clone, Debug, Default)]
pub struct Ceremony {
    /// Each value as `flat_cased` writes it, byte for byte as it is pinned,
    /// and its placeholder, in the order they are replaced: a value that
    /// holds another first (the log key holds the origin).
    values: Vec<(String, &'static str)>,
    /// The witness count, quorum and maximum age, each with the words the
    /// scripts write around it and its placeholder.
    numbers: Vec<(&'static str, String, &'static str, &'static str)>,
    /// The dates of the pins, each replaced after `PIN_DATE_AFTER` only.
    dates: Vec<String>,
}

/// The body of `pub const RELEASE` in `src`, a source a pin writes: `None`
/// when it is `None`, else the fields of its `Pin`.
fn release_pin<'a>(rel: &str, src: &'a str) -> Result<Option<&'a str>, String> {
    if src.contains("pub const RELEASE: Option<Pin> = None;") {
        return Ok(None);
    }
    let open = "pub const RELEASE: Option<Pin> = Some(Pin {";
    let at = src
        .find(open)
        .ok_or_else(|| format!("{rel}: no RELEASE, None or Some(Pin {{ .. }})"))?;
    let body = &src[at + open.len()..];
    let end = body
        .find("\n});")
        .ok_or_else(|| format!("{rel}: RELEASE has no end"))?;
    Ok(Some(&body[..end]))
}

/// The string field `name` of the pin `body` (`release_pin`).
fn pin_str(rel: &str, body: &str, name: &str) -> Result<String, String> {
    let at = body
        .find(&format!("{name}:"))
        .ok_or_else(|| format!("{rel}: RELEASE has no {name}"))?;
    let rest = body[at + name.len() + 1..].trim_start();
    let value = rest
        .strip_prefix('"')
        .and_then(|r| r.split_once('"'))
        .ok_or_else(|| format!("{rel}: RELEASE: {name} is not a string"))?
        .0;
    Ok(value.to_string())
}

/// The number field `name` of the pin `body` (`release_pin`).
fn pin_num(rel: &str, body: &str, name: &str) -> Result<String, String> {
    let at = body
        .find(&format!("{name}: "))
        .ok_or_else(|| format!("{rel}: RELEASE has no {name}"))?;
    let digits: String = body[at + name.len() + 2..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    if digits.is_empty() {
        return Err(format!("{rel}: RELEASE: {name} is not a number"));
    }
    Ok(digits)
}

/// The date the doc of `RELEASE` in `src` says the pin was written on.
fn pin_date(rel: &str, src: &str, doc: &str) -> Result<String, String> {
    let at = src
        .find(doc)
        .ok_or_else(|| format!("{rel}: RELEASE is pinned, and no {doc:?}"))?;
    let date: String = src[at + doc.len()..].chars().take(10).collect();
    let ok = date.len() == 10
        && date.char_indices().all(|(i, c)| {
            if i == 4 || i == 7 {
                c == '-'
            } else {
                c.is_ascii_digit()
            }
        });
    if !ok {
        return Err(format!("{rel}: {doc:?} is followed by no date"));
    }
    Ok(date)
}

/// Where the text that starts at `at` in `text` stops saying `lower`, a
/// text in lower case, whatever its own case: the end of the shortest run
/// of characters from `at` whose lower case is `lower`.
fn says_at(text: &str, at: usize, lower: &str) -> Option<usize> {
    let mut left = lower;
    let mut end = at;
    for c in text[at..].chars() {
        if left.is_empty() {
            break;
        }
        for l in c.to_lowercase() {
            left = left.strip_prefix(l)?;
        }
        end += c.len_utf8();
    }
    left.is_empty().then_some(end)
}

/// The first place from `from` where `text` says `lower`, a text in lower
/// case, whatever its own case (`says_at`): its start and its end.
fn says(text: &str, from: usize, lower: &str) -> Option<(usize, usize)> {
    text[from..]
        .char_indices()
        .map(|(i, _)| from + i)
        .find_map(|i| says_at(text, i, lower).map(|end| (i, end)))
}

/// `text` with `value` replaced by `placeholder` wherever it is written
/// byte for byte, in the case of `value`: a URL, a key or a name in another
/// case is another value. `before`, in lower case, comes just before the
/// value in any case and stays as `text` writes it.
fn mask_value(text: &str, before: &str, value: &str, placeholder: &str) -> String {
    if value.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    while let Some((at, mid)) = says(text, from, before) {
        if !text[mid..].starts_with(value) {
            let next = at + text[at..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&text[from..next]);
            from = next;
            continue;
        }
        out.push_str(&text[from..mid]);
        out.push_str(placeholder);
        from = mid + value.len();
    }
    out.push_str(&text[from..]);
    out
}

/// `text` with each `before value after` replaced by `before placeholder
/// after`, where `value` is no part of a longer word or number; the three
/// are in lower case and `text` says them in any case, which it keeps
/// around the placeholder.
fn mask_bounded(text: &str, before: &str, value: &str, after: &str, placeholder: &str) -> String {
    let word = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    while let Some((at, mid)) = says(text, from, before) {
        let found = says_at(text, mid, value)
            .and_then(|v| says_at(text, v, after).map(|end| (v, end)))
            .filter(|_| !value.is_empty());
        let Some((v, end)) = found else {
            let next = at + text[at..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&text[from..next]);
            from = next;
            continue;
        };
        let alone = (!before.is_empty() || !word(text[..at].chars().next_back()))
            && (!after.is_empty() || !word(text[end..].chars().next()));
        out.push_str(&text[from..mid]);
        out.push_str(if alone { placeholder } else { &text[mid..v] });
        out.push_str(&text[v..end]);
        from = end;
    }
    out.push_str(&text[from..]);
    out
}

impl Ceremony {
    /// The values pinned in the tree whose sources `read` reads: none for
    /// a pin that is `None`.
    pub fn of(read: &dyn Fn(&str) -> String) -> Result<Ceremony, String> {
        let mut c = Ceremony::default();
        let (krel, lrel) = (
            "x0ne-infer/src/archive_key.rs",
            "x0ne-infer/src/transparency.rs",
        );
        let (key, log) = (read(krel), read(lrel));
        let mut fpr = None;
        if let Some(pin) = release_pin(krel, &key)? {
            fpr = Some(pin_str(krel, pin, "primary_fingerprint")?);
            c.dates.push(pin_date(
                krel,
                &key,
                "/// The release pin of the signing ceremony, written on ",
            )?);
        }
        if let Some(pin) = release_pin(lrel, &log)? {
            c.values.push((pin_str(lrel, pin, "log_key")?, "<log key>"));
            let list = pin
                .split_once("witnesses: &[")
                .and_then(|(_, r)| r.split_once(']'))
                .ok_or_else(|| format!("{lrel}: RELEASE has no witnesses"))?
                .0;
            let witnesses: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
            for w in &witnesses {
                c.values.push(((*w).to_string(), "<witness>"));
            }
            c.values.push((pin_str(lrel, pin, "tiles")?, "<tiles>"));
            c.values
                .push((pin_str(lrel, pin, "origin")?, "<log origin>"));
            c.numbers.push((
                "",
                witnesses.len().to_string(),
                " witnesses",
                "<witness count>",
            ));
            c.numbers
                .push(("quorum ", pin_num(lrel, pin, "quorum")?, "", "<quorum>"));
            c.numbers.push((
                "maximum age ",
                pin_num(lrel, pin, "max_age_s")?,
                " s",
                "<max age>",
            ));
            c.dates.push(pin_date(
                lrel,
                &log,
                "/// The release pin of the transparency log, written on ",
            )?);
        }
        if let Some(f) = fpr {
            c.values.push((f, "<fingerprint>"));
        }
        for (v, _) in &mut c.values {
            *v = flat_cased(v);
        }
        Ok(c)
    }

    /// The flattened `unit`, in the case of its text (`flat_cased`), with
    /// each value of the ceremony replaced by its placeholder where the
    /// unit writes it byte for byte, as it is pinned (a unit in lower case
    /// no longer holds a value that has an upper case letter); the rest of
    /// the unit keeps its case, and is folded after this, not before: `<fingerprint>`, `<log key>`, `<witnesses>` (the list,
    /// joined by ", "), `<tiles>`, `<log origin>`, `<witness count>`
    /// before "witnesses", `<quorum>` after "quorum", `<max age>` after
    /// "maximum age", and `<pin date>` after the words of `PIN_DATE_AFTER`.
    pub fn mask(&self, unit: &str) -> String {
        let mut u = unit.to_string();
        for (v, p) in &self.values {
            u = mask_value(&u, "", v, p);
        }
        while u.contains("<witness>, <witness>") {
            u = u.replace("<witness>, <witness>", "<witness>");
        }
        u = u.replace("<witness>", "<witnesses>");
        for (before, v, after, p) in &self.numbers {
            u = mask_bounded(&u, before, v, after, p);
        }
        for d in &self.dates {
            for a in PIN_DATE_AFTER {
                u = mask_value(&u, &format!("{a} "), d, "<pin date>");
            }
        }
        u
    }
}

/// The register held to the units `units` of the file `rel` in the state
/// `state`, whose pins wrote the values `ceremony`: each that names a pin
/// is listed for `rel` in that state, each listed for `rel` in another
/// state only is listed in this one too, and each entry listed for `rel` in
/// that state is among them or among `tests` (`claim_test_docs`, which
/// need not be listed). A unit matches an entry as it is, or masked
/// (`Ceremony::mask`) when the entry is not listed for the state that pins
/// nothing. Each that is not, as a line of a message; a unit not listed at
/// all carries its stub for this state, masked, in the case `cases` gives
/// it (`claim_cases`; as it is when they give none).
pub fn register_check_file(
    claims: &[Claim],
    state: State,
    rel: &str,
    units: &[String],
    tests: &[String],
    ceremony: &Ceremony,
    cases: &HashMap<String, Vec<String>>,
) -> Vec<String> {
    let mut wrong = Vec::new();
    let st = state.name();
    let mut by_unit: HashMap<&str, Vec<&Claim>> = HashMap::new();
    for c in claims.iter().filter(|c| c.files.iter().any(|f| f == rel)) {
        by_unit.entry(c.unit.as_str()).or_default().push(c);
    }
    // The entries that list `u` as its text writes it in the case `cased`.
    let listed = |u: &str, cased: &str| -> Vec<&Claim> {
        let masked = ceremony.mask(cased).to_lowercase();
        let mut out: Vec<&Claim> = by_unit.get(u).cloned().unwrap_or_default();
        if masked != u {
            out.extend(
                by_unit
                    .get(masked.as_str())
                    .into_iter()
                    .flatten()
                    .filter(|c| !c.states.contains(&State::Unpinned)),
            );
        }
        out
    };
    let mut here: HashSet<usize> = HashSet::new();
    for (u, test) in units
        .iter()
        .map(|u| (u, false))
        .chain(tests.iter().map(|u| (u, true)))
    {
        // A unit written in two cases is listed when each case is.
        let own = [u.clone()];
        let written = cases.get(u).map_or(&own[..], Vec::as_slice);
        let mut every = true;
        let mut listed_by: Vec<&Claim> = Vec::new();
        for cased in written {
            let l = listed(u, cased);
            every &= l.iter().any(|c| c.states.contains(&state));
            listed_by.extend(l);
        }
        let listed = listed_by;
        here.extend(listed.iter().map(|c| c.line));
        if every {
            continue;
        }
        if let Some(c) = listed.first() {
            wrong.push(format!(
                "{rel}: a unit the register does not list in the state {st} ({} lists it for \
                 {}): \"{u}\"",
                c.at,
                state_names(&c.states)
            ));
        } else if !test && is_claim(u) {
            wrong.push(format!(
                "{rel}: a unit the register does not list in the state {st}: \"{u}\"; its stub \
                 for this state:\n-- {st}: TODO\n{}",
                ceremony.mask(written.last().unwrap_or(u))
            ));
        }
    }
    for c in by_unit.values().flatten() {
        if c.states.contains(&state) && !here.contains(&c.line) {
            wrong.push(format!(
                "{rel}: the register lists in the state {st} a unit that is not there ({}): \
                 \"{}\"",
                c.at, c.shown
            ));
        }
    }
    wrong.sort();
    wrong
}

/// The register `claims` held to the texts `files` (`claim_files`), each
/// read by `read`, in the state `state` (`register_check_file`, with the
/// values its pins wrote, `Ceremony::of`, and the docs of the tests of
/// `CLAIM_DOCS`), and each file of an entry a text the register reads. Each
/// that is not, as a line of a message.
pub fn register_check(
    claims: &[Claim],
    state: State,
    files: &[String],
    read: &dyn Fn(&str) -> String,
) -> Vec<String> {
    let mut wrong = Vec::new();
    for c in claims {
        for rel in &c.files {
            if !files.contains(rel) {
                wrong.push(format!(
                    "{rel}: not a text the register reads, and named at {}",
                    c.at
                ));
            }
        }
    }
    let ceremony = match Ceremony::of(read) {
        Ok(c) => c,
        Err(e) => {
            wrong.push(e);
            return wrong;
        }
    };
    for rel in files {
        let text = read(rel);
        match (
            claim_units(rel, &text),
            claim_test_docs(rel, &text),
            claim_cases(rel, &text),
        ) {
            (Ok(units), Ok(tests), Ok(cases)) => {
                wrong.extend(register_check_file(
                    claims, state, rel, &units, &tests, &ceremony, &cases,
                ));
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => wrong.push(e),
        }
    }
    wrong
}

/// The files of a copy of the tree, by relative path, but its `.git`.
pub type Files = BTreeMap<String, Vec<u8>>;

/// Every file under `root` but `.git`, by its path relative to `root`.
pub fn files_of(root: &Path) -> Files {
    fn walk(root: &Path, dir: &Path, out: &mut Files) {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|e| e.expect("entry").path())
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n != ".git") {
                    walk(root, &p, out);
                }
            } else {
                let rel = p.strip_prefix(root).expect("under the root");
                let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                out.insert(rel.to_string_lossy().into_owned(), bytes);
            }
        }
    }
    let mut out = Files::new();
    walk(root, root, &mut out);
    out
}

/// The register held to the tree at `root` in the states of the ceremony at
/// once: `states`, the files of a copy of the tree in each (`files_of`),
/// the files of the pinned copy read there, the others in `root`, the same
/// in every state. Every unit of every text the register reads, and of
/// every file a pin writes, is listed for exactly the states it is in when
/// it names a pin (`is_claim`) or when it is not in every state, that is
/// when a pin writes it or takes it out, and so is each doc of a test a pin
/// writes or takes out (`claim_test_docs`); a unit listed is listed for
/// exactly its states; every entry is in its files. A unit of a pinned
/// state that is not in the first state, which pins nothing, is read masked
/// (`Ceremony::mask`, with the values that state's pins wrote). A text a
/// pin writes that is of no kind the register reads fails (a binary file,
/// the keyring, has no units). An entry writes its unit in the case one of
/// its files writes it in (`claim_cases`), masked the same way. The failure
/// prints a stub entry for each unit missing, in that case.
pub fn register_check_states(
    claims: &[Claim],
    root: &Path,
    states: &[(State, Files)],
) -> Result<(), String> {
    let mut wrong = Vec::new();
    let mut files = claim_files(root);
    let removed = not_read(root);
    let copied: BTreeSet<&String> = states.iter().flat_map(|(_, f)| f.keys()).collect();
    for rel in &copied {
        let versions: Vec<Option<&Vec<u8>>> = states.iter().map(|(_, f)| f.get(*rel)).collect();
        if versions.windows(2).all(|w| w[0] == w[1]) || files.contains(rel) {
            continue;
        }
        if read_kind(rel) && !removed_by(&removed, rel) {
            files.push((*rel).clone());
        } else if versions
            .iter()
            .flatten()
            .all(|b| std::str::from_utf8(b).is_ok())
        {
            wrong.push(format!(
                "{rel}: a text a pin writes, of no kind the register reads"
            ));
        }
    }
    let read_in = |f: &Files, rel: &str| -> Option<String> {
        if copied.iter().any(|c| c.as_str() == rel) {
            f.get(rel).map(|b| String::from_utf8_lossy(b).into_owned())
        } else {
            std::fs::read_to_string(root.join(rel)).ok()
        }
    };
    let mut ceremonies = Vec::new();
    for (_, f) in states {
        match Ceremony::of(&|rel| read_in(f, rel).unwrap_or_default()) {
            Ok(c) => ceremonies.push(c),
            Err(e) => {
                wrong.push(e);
                ceremonies.push(Ceremony::default());
            }
        }
    }
    let mut order: Vec<(String, String)> = Vec::new();
    let mut seen: HashMap<(String, String), Vec<State>> = HashMap::new();
    let mut test_order: Vec<(String, String)> = Vec::new();
    let mut test_seen: HashMap<(String, String), Vec<State>> = HashMap::new();
    let mut shown: HashMap<(String, String), String> = HashMap::new();
    for rel in &files {
        let mut none: (HashSet<String>, HashSet<String>) = Default::default();
        for ((state, f), ceremony) in states.iter().zip(&ceremonies) {
            let Some(text) = read_in(f, rel) else {
                continue;
            };
            let tests = if copied.contains(rel) {
                claim_test_docs(rel, &text)
            } else {
                Ok(Vec::new())
            };
            let (units, tests, cases) =
                match (claim_units(rel, &text), tests, claim_cases(rel, &text)) {
                    (Ok(u), Ok(t), Ok(c)) => (u, t, c),
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                        wrong.push(e);
                        continue;
                    }
                };
            if *state == State::Unpinned {
                none = (
                    units.iter().cloned().collect(),
                    tests.iter().cloned().collect(),
                );
            }
            let units = units.into_iter().map(|u| (u, false));
            let units = units.chain(tests.into_iter().map(|u| (u, true)));
            // Each case a text writes a unit in is a unit of its own here.
            let units = units.flat_map(|(u, test)| {
                let written = cases.get(&u).cloned().unwrap_or_else(|| vec![u.clone()]);
                written
                    .into_iter()
                    .map(move |cased| (u.clone(), cased, test))
            });
            for (u, cased, test) in units {
                let in_none = if test { &none.1 } else { &none.0 };
                let (u, cased) = if *state == State::Unpinned || in_none.contains(&u) {
                    (u, cased)
                } else {
                    let masked = ceremony.mask(&cased);
                    (masked.to_lowercase(), masked)
                };
                shown.entry((rel.clone(), u.clone())).or_insert(cased);
                let (order, seen) = if test {
                    (&mut test_order, &mut test_seen)
                } else {
                    (&mut order, &mut seen)
                };
                let key = (rel.clone(), u);
                let at = seen.entry(key.clone()).or_default();
                if at.is_empty() {
                    order.push(key);
                }
                if !at.contains(state) {
                    at.push(*state);
                }
            }
        }
    }
    for key in test_order {
        let present = &test_seen[&key];
        if present.len() == states.len() {
            continue;
        }
        let at = seen.entry(key.clone()).or_default();
        if at.is_empty() {
            order.push(key);
        }
        for s in present {
            if !at.contains(s) {
                at.push(*s);
            }
        }
    }
    for c in claims {
        for rel in &c.files {
            if !files.contains(rel) {
                wrong.push(format!(
                    "{rel}: not a text the register reads, and named at {}",
                    c.at
                ));
            } else if !seen.contains_key(&(rel.clone(), c.unit.clone())) {
                wrong.push(format!(
                    "{rel}: {} lists a unit that is in no state of it: \"{}\"",
                    c.at, c.shown
                ));
            }
        }
    }
    let mut stubs: Vec<(String, Vec<State>, Vec<String>)> = Vec::new();
    let mut cased: HashMap<usize, (bool, &Claim, &String)> = HashMap::new();
    for key in &order {
        let (rel, unit) = key;
        let present = &seen[key];
        let names = state_names(present);
        match claims
            .iter()
            .find(|c| c.unit == *unit && c.files.contains(rel))
        {
            Some(c) => {
                let written = shown.get(key).unwrap_or(unit);
                let as_written = cased.entry(c.line).or_insert((false, c, written));
                as_written.0 |= c.shown == *written;
                if state_names(&c.states) != names {
                    wrong.push(format!(
                        "{rel}: {} lists for {} a unit that is in {names}: \"{unit}\"",
                        c.at,
                        state_names(&c.states)
                    ));
                }
            }
            None if is_claim(unit) || present.len() < states.len() => {
                let why = if is_claim(unit) {
                    "it names a pin"
                } else {
                    "a pin writes it or takes it out"
                };
                wrong.push(format!(
                    "{rel}: a unit the register does not list in {names} ({why}): \"{unit}\""
                ));
                match stubs
                    .iter_mut()
                    .find(|(u, s, _)| u == unit && state_names(s) == names)
                {
                    Some((_, _, fs)) => fs.push(rel.clone()),
                    None => stubs.push((unit.clone(), present.clone(), vec![rel.clone()])),
                }
            }
            None => {}
        }
    }
    let mut miscased: Vec<&(bool, &Claim, &String)> = cased.values().filter(|c| !c.0).collect();
    miscased.sort_by_key(|c| c.1.line);
    for (_, c, written) in miscased {
        wrong.push(format!(
            "{}: {} lists a unit in another case than its text writes it: \"{written}\"",
            c.files[0], c.at
        ));
    }
    if wrong.is_empty() {
        return Ok(());
    }
    let mut text = wrong.join("\n");
    if !stubs.is_empty() {
        text.push_str("\n\nA stub entry for each unit missing, its why to write:\n");
        let mut last: Option<&Vec<String>> = None;
        for (unit, st, fs) in &stubs {
            if last != Some(fs) {
                text.push_str(&format!("\n== {}\n", fs.join(" ")));
                last = Some(fs);
            }
            let written = shown.get(&(fs[0].clone(), unit.clone())).unwrap_or(unit);
            text.push_str(&format!("-- {}: TODO\n{written}\n\n", state_names(st)));
        }
    }
    Err(format!("{text}\n{}", register_help()))
}

/// `python3 -I ci/features.py --check` in the tree at `root`: FEATURES.toml
/// passes its rules and FEATURES.md is what the script writes from it, as
/// the step `features` of `make ci` asks.
pub fn features_check(root: &Path) -> Result<(), String> {
    let out = Command::new("python3")
        .args(["-I", "ci/features.py", "--check"])
        .current_dir(root)
        .output()
        .map_err(|e| format!("python3: {e} (make ci runs it in its container)"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "ci/features.py --check in {}:\n{}{}",
            root.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

/// `rustfmt --check` on one file, with the workspace's edition: what `make ci`
/// (`cargo fmt -- --check`) says of it. rustfmt 1.9 exits 0 on a diff
/// read from stdin, so the file is given by its path.
pub fn rustfmt_clean(file: &Path) -> Result<(), String> {
    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml"))
            .map_err(|e| format!("workspace Cargo.toml: {e}"))?;
    let edition = manifest
        .lines()
        .find_map(|l| l.trim().strip_prefix("edition = \""))
        .and_then(|l| l.strip_suffix('"'))
        .ok_or("workspace Cargo.toml: no edition")?;
    let out = Command::new("rustfmt")
        .args(["--edition", edition, "--check"])
        .arg(file)
        .output()
        .map_err(|e| format!("rustfmt: {e} (make ci runs it in its container)"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{}: not as rustfmt formats it\n{}{}",
            file.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

/// `git <args>` in `dir`, its standard output trimmed. scripts/pin-archive-key.sh
/// compares its check's commit with the tree's HEAD, so its tests need git:
/// without it they fail. No GIT_* variable is inherited: run from a git
/// hook, which sets GIT_DIR, a test would else commit into the repository
/// of the hook. No maintenance runs after a commit: from git 2.55 the one
/// it starts in the background still holds a lock in `.git/objects` when
/// the commit returns, and a test that walks the tree then finds the lock
/// gone.
pub fn git(dir: &Path, args: &[&str]) -> String {
    let mut cmd = Command::new("git");
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(name);
        }
    }
    let out = cmd
        .arg("-C")
        .arg(dir)
        .args(["-c", "user.name=t", "-c", "user.email=t@invalid"])
        .args([
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "maintenance.auto=false",
            "-c",
            "gc.auto=0",
        ])
        .args(args)
        .output()
        .expect("git: the pin script needs it, and so do its tests");
    assert!(
        out.status.success(),
        "git {args:?} in {}: {}",
        dir.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

/// Takes the write bit of group and others off `dir` and every directory
/// and file under it: the pin scripts write only in directories, and read
/// only files, that their owner alone can change, and a test tree made
/// under a umask of 002 would be refused.
pub fn owner_only_dirs(dir: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    let close = |path: &Path| {
        let mode = std::fs::metadata(path).unwrap().permissions().mode();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode & 0o7755)).unwrap();
    };
    close(dir);
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            owner_only_dirs(&entry.path());
        } else if kind.is_file() {
            close(&entry.path());
        }
    }
}

/// Commits every file of `dir` (a git tree is made of it first): its HEAD.
pub fn commit_all(dir: &Path, message: &str) -> String {
    if !dir.join(".git").exists() {
        git(dir, &["init", "-q"]);
    }
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "--allow-empty", "-m", message]);
    git(dir, &["rev-parse", "HEAD"])
}

/// A stand-in, in `dir`, for a build of x0ne-engine-tlog that says `built`
/// of itself ("built from git <commit>", or "built without a commit"): it
/// runs `real`, this build's own check, and rewrites the end of its verdict
/// line. A test binary carries no commit of the temporary tree it checks.
pub fn check_saying(dir: &Path, real: &str, built: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let path = dir.join("x0ne-engine-tlog");
    std::fs::write(
        &path,
        format!(
            "#!/bin/sh\nout=$('{real}' \"$@\") || exit $?\n\
             printf '%s\\n' \"$out\" | sed 's/; built [^;]*$/; {built}/'\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// `check_saying` for a build stamped with `commit` (X0NE_GIT_SHA).
pub fn check_built_from(dir: &Path, real: &str, commit: &str) -> PathBuf {
    check_saying(dir, real, &format!("built from git {commit}"))
}
