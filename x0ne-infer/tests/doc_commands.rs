//! The documentation gives one command, `x0ne`: no public text tells its reader
//! to type a command of x0ne-engine (`x0ne-engine pull`, `x0ne-engine cloud up`),
//! which `x0ne` takes with the same command line.
//!
//! The commands are the ones x0ne hands over, read from its source (x0ne-cli,
//! `ENGINE_COMMANDS`). The texts are every Markdown file of the tree and
//! FEATURES.toml, CHANGELOG.md down to its first released version; not the paths
//! a workspace added to the tree leaves out (`pinned_tree::not_read`).
//! x0ne-engine alone names the program, its package, its archive or a directory,
//! and passes.
//!
//! `KEPT` lists each occurrence that stays, with the reason: a dated record, a
//! message quoted as the program prints it, the program named by its path. An
//! excerpt is found once in its file and holds one command, so an entry excuses
//! one occurrence, and an entry that excuses none fails.
//!
//! Not seen: an option between the program and its command
//! (`x0ne-engine --catalog <file> pull`), and the two in separate code spans.
//!
//! A failure means a text gives a command by the program's name: write `x0ne`,
//! or, when the text is a record, add its entry to `KEPT`.

use std::path::{Path, PathBuf};

#[path = "support/pinned_tree.rs"]
mod pinned_tree;

const PROGRAM: &str = "x0ne-engine";

/// The occurrences that stay: the file, an excerpt of it (white space flattened)
/// that holds one command, and why it is not a command to type today.
const KEPT: &[(&str, &str, &str)] = &[
    (
        "bench/results/2026-11-04-h100-tdx-cc-core-e2e/README.md",
        "on the product path: `x0ne-engine cloud up`, its relay",
        "the record of the run of 2026-11-04, before any release had x0ne",
    ),
    (
        "docs/ci-local.md",
        "with its `x0ne-engine cloud --help`",
        "the line step build-cloud of ci/inside.sh runs",
    ),
    (
        "docs/cloud.md",
        "target/release/x0ne-engine cloud --help",
        "the program just built, by its path: the line make ci and the workflow run \
         (doc_claims_follow_code.rs)",
    ),
    (
        "docs/cloud.md",
        "`up` prints `x0ne-engine cloud: the relay refused (N): <reason>; no token was asked",
        "a message, as x0ne-engine-cloud prints it",
    ),
    (
        "docs/cloud.md",
        "is printed as `x0ne-engine cloud: the relay refused (N): <reason>; nothing was created`",
        "a message, as x0ne-engine-cloud prints it",
    ),
    (
        "docs/hardware-runs.md",
        "0.2.0-beta.5: `x0ne-engine cloud image import`",
        "the record of the run of 2026-10-17",
    ),
    (
        "docs/hardware-runs.md",
        "then `x0ne-engine cloud run qwen3:8b`",
        "the record of the run of 2026-10-17",
    ),
    (
        "docs/hardware-runs.md",
        "(`x0ne-engine cloud up` reads the serial console until the verdict",
        "the record of the third VM of 2026-10-25",
    ),
    (
        "docs/hardware-runs.md",
        "Then `x0ne-engine cloud up` refused the",
        "the record of the attempt of 2026-11-04",
    ),
    (
        "docs/hardware-runs.md",
        "$ x0ne-engine cloud up --project <project>",
        "the session of 2026-10-18 as recorded",
    ),
    (
        "docs/hardware-runs.md",
        "Limits: x0ne-engine cloud status --limits",
        "the output of that session as recorded",
    ),
    (
        "docs/limitations.md",
        "`x0ne-engine catalog`, typed by its own name,",
        "the measure is of the program typed by its own name, beside x0ne refused",
    ),
    (
        "docs/running.md",
        "target/release/x0ne-engine catalog",
        "the program just built, by its path: that build makes no x0ne",
    ),
    (
        "docs/running.md",
        "- `x0ne-engine catalog` lists the eight models",
        "what the line above it prints, in a build that makes no x0ne",
    ),
    (
        "docs/running.md",
        "- `x0ne-engine cloud …` needs one more binary",
        "the same build, which makes no x0ne",
    ),
    (
        "x0ne-infer/THREAT_MODEL.md",
        "0.2.0-beta.5 on 2026-10-17, through `x0ne-engine cloud run`",
        "the record of the run of 2026-10-17: that version had no x0ne",
    ),
];

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate sits in a workspace")
        .to_path_buf()
}

fn read(rel: &str) -> String {
    let p = workspace().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The commands x0ne hands to x0ne-engine: the strings of `ENGINE_COMMANDS`.
fn engine_commands() -> Vec<String> {
    let src = read("x0ne-cli/src/main.rs");
    let at = src
        .find("\nconst ENGINE_COMMANDS: ")
        .expect("x0ne-cli/src/main.rs: ENGINE_COMMANDS");
    let list = &src[at..at + src[at..].find("];").expect("the end of ENGINE_COMMANDS")];
    let list = &list[list.find("= [").expect("the list of ENGINE_COMMANDS")..];
    list.split('"')
        .skip(1)
        .step_by(2)
        .map(String::from)
        .collect()
}

/// The public texts of the tree and what of each is read.
fn texts() -> Vec<(String, String)> {
    pinned_tree::claim_files(&workspace())
        .into_iter()
        .filter(|rel| {
            rel == "FEATURES.toml" || Path::new(rel).extension().is_some_and(|x| x == "md")
        })
        .map(|rel| {
            let mut text = read(&rel);
            if rel == "CHANGELOG.md" {
                let released = text.find("\n## 0.").expect("a released version");
                text.truncate(released);
            }
            (rel, text)
        })
        .collect()
}

/// A text with its white space flattened, and where each word comes from.
struct Flat {
    text: String,
    /// The offset in `text` and the line of each word.
    words: Vec<(usize, usize)>,
}

/// `raw` flattened. The marks that open a line (a quote's `>`, a comment's `#`)
/// are left out: a command wrapped there reads as one.
fn flat(raw: &str) -> Flat {
    let mut out = Flat {
        text: String::new(),
        words: Vec::new(),
    };
    for (n, line) in raw.lines().enumerate() {
        let mut opened = false;
        for word in line.split_whitespace() {
            if !opened && word.chars().all(|c| matches!(c, '>' | '#')) {
                continue;
            }
            opened = true;
            if !out.text.is_empty() {
                out.text.push(' ');
            }
            out.words.push((out.text.len(), n + 1));
            out.text.push_str(word);
        }
    }
    out
}

/// A command given by the program's name: its line, and its range in the text.
#[derive(Debug)]
struct Hit {
    line: usize,
    from: usize,
    to: usize,
}

/// Whether `c` continues a name: `x0ne-engine-cloud`, `my-x0ne-engine`, `pull_served`.
fn in_name(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '-' | '_')
}

fn hits(flat: &Flat, commands: &[String]) -> Vec<Hit> {
    let word = |i: usize| {
        let at = flat.words[i].0;
        flat.text[at..].split(' ').next().unwrap_or_default()
    };
    (1..flat.words.len())
        .filter_map(|i| {
            // "x0ne-engine pull", "`x0ne-engine` pull", "`x0ne-engine`: pull".
            let program = word(i - 1).trim_end_matches(['`', '*', '"', ':']);
            let before = program.strip_suffix(PROGRAM)?;
            let command = word(i);
            let len = command.find(|c| !in_name(c)).unwrap_or(command.len());
            if before.ends_with(in_name) || !commands.iter().any(|c| *c == command[..len]) {
                return None;
            }
            Some(Hit {
                line: flat.words[i - 1].1,
                from: flat.words[i - 1].0 + before.len(),
                to: flat.words[i].0 + len,
            })
        })
        .collect()
}

/// What is wrong in `texts`: each command given by the program's name that no
/// entry of `kept` covers, and each entry that does not cover exactly one.
fn wrong(
    texts: &[(String, String)],
    kept: &[(&str, &str, &str)],
    commands: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    let mut covered = vec![0usize; kept.len()];
    for (rel, raw) in texts {
        let flat = flat(raw);
        let entries: Vec<(usize, usize, usize)> = kept
            .iter()
            .enumerate()
            .filter(|(_, (file, _, _))| file == rel)
            .filter_map(|(k, (_, excerpt, _))| {
                let found: Vec<usize> =
                    flat.text.match_indices(excerpt).map(|(at, _)| at).collect();
                match found[..] {
                    [at] => Some((k, at, at + excerpt.len())),
                    _ => {
                        out.push(format!(
                            "KEPT: {rel}: {excerpt:?} is found {} times",
                            found.len()
                        ));
                        None
                    }
                }
            })
            .collect();
        for hit in hits(&flat, commands) {
            let by: Vec<usize> = entries
                .iter()
                .filter(|(_, from, to)| *from <= hit.from && hit.to <= *to)
                .map(|(k, _, _)| *k)
                .collect();
            if by.is_empty() {
                out.push(format!(
                    "{rel}:{}: {:?}: the documentation gives x0ne, which takes the same command line",
                    hit.line,
                    &flat.text[hit.from..hit.to]
                ));
            }
            for k in by {
                covered[k] += 1;
            }
        }
    }
    for ((file, excerpt, why), n) in kept.iter().zip(covered) {
        if n != 1 {
            out.push(format!(
                "KEPT: {file}: {excerpt:?} covers {n} commands, not one"
            ));
        }
        if why.trim().is_empty() {
            out.push(format!("KEPT: {file}: {excerpt:?} has no reason"));
        }
    }
    out
}

#[test]
fn the_documentation_gives_the_one_command_x0ne() {
    let wrong = wrong(&texts(), KEPT, &engine_commands());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The scan reaches the texts a reader starts from, with x0ne's own list.
#[test]
fn the_scan_reads_the_public_texts_and_the_commands_of_x0ne() {
    let commands = engine_commands();
    for c in ["pull", "list", "catalog", "verify", "rm", "path", "cloud"] {
        assert!(
            commands.iter().any(|x| x == c),
            "{c} is not in {commands:?}"
        );
    }
    let texts = texts();
    for rel in [
        "README.md",
        "FEATURES.md",
        "FEATURES.toml",
        "LICENSING.md",
        "CHANGELOG.md",
        "docs/cloud.md",
        "docs/pull-run.md",
        "x0ne-infer/THREAT_MODEL.md",
    ] {
        assert!(texts.iter().any(|(r, _)| r == rel), "{rel} is not read");
    }
}

/// What `wrong` says of a made-up file that holds `raw`, with its entries `kept`.
fn said(raw: &str, kept: &[(&str, &str, &str)]) -> Vec<String> {
    wrong(&[("t.md".into(), raw.into())], kept, &engine_commands())
}

#[test]
fn a_command_given_by_the_program_is_seen_however_it_is_written() {
    for raw in [
        "x0ne-engine pull qwen3:0.6b",
        "Type `x0ne-engine list`.",
        "# `x0ne-engine`: pull, list, rm",
        "`x0ne-engine` catalog",
        "**x0ne-engine** verify",
        "target/release/x0ne-engine rm qwen3:0.6b",
        "refused. `x0ne-engine\ncloud up|run --model-key`",
        "> `x0ne-engine\n> path qwen3:0.6b`",
        "# x0ne-engine\n#   cloud status",
        "sentence_en = \"x0ne-engine cloud creates the VM\"",
        "$(x0ne-engine path qwen3:0.6b)",
    ] {
        let said = said(raw, &[]);
        assert_eq!(said.len(), 1, "{raw:?}: {said:?}");
        assert!(said[0].starts_with("t.md:1: "), "{said:?}");
    }
}

#[test]
fn the_program_its_package_and_the_command_x0ne_pass() {
    for raw in [
        "x0ne pull qwen3:0.6b",
        "x0ne-engine-cloud path",
        "`x0ne-engine-proxy` verify",
        "x0ne-engine: qwen3:0.6b: 4 files match their sha256",
        "the `x0ne-engine` package",
        "`x0ne-engine` lists the models",
        "-> ../lib/x0ne/bin/x0ne-engine`: `rm ~/.local/bin/x0ne-engine`",
        "x0ne-engine cloud-config",
    ] {
        assert_eq!(said(raw, &[]), Vec::<String>::new(), "{raw:?}");
    }
}

/// An entry excuses the one occurrence its excerpt holds, and nothing else.
#[test]
fn an_exception_covers_one_command_exactly() {
    let raw = "On 2026-10-17, `x0ne-engine cloud run`. Type `x0ne-engine cloud up`.";
    let run = ("t.md", "On 2026-10-17, `x0ne-engine cloud run`", "a record");
    let up = ("t.md", "Type `x0ne-engine cloud up`", "a reason");
    assert_eq!(said(raw, &[run, up]), Vec::<String>::new());
    assert_eq!(
        said(raw, &[run]).len(),
        1,
        "the other occurrence is not excused"
    );
    for (kept, why) in [
        (
            ("t.md", "`x0ne-engine cloud", "found twice"),
            "is found 2 times",
        ),
        (("t.md", "On 2026-10-18", "not there"), "is found 0 times"),
        (
            ("t.md", "On 2026-10-17", "holds no command"),
            "covers 0 commands",
        ),
        (("t.md", raw, "holds two"), "covers 2 commands"),
        (
            ("gone.md", "x0ne-engine cloud", "no such file"),
            "covers 0 commands",
        ),
        ((run.0, run.1, " "), "has no reason"),
    ] {
        let said = said(raw, &[kept]);
        assert!(said.iter().any(|s| s.contains(why)), "{kept:?}: {said:?}");
    }
}
