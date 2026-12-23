//! What the TLS of the attested channel is built from: rustls' aws-lc-rs
//! provider, whose C library is the one `Cargo.lock` names and never the
//! build machine's, at one version in every lock file of the tree; and no code a
//! build ships names rustls' ring provider, which has no hybrid key
//! exchange group and was this channel's until 2026-12-11.

use std::path::{Path, PathBuf};

#[path = "support/shipped_code.rs"]
mod shipped_code;

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the crate sits in a workspace")
        .to_path_buf()
}

fn read(relative: &str) -> String {
    let p = workspace().join(relative);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// The lines of `text` that are not comments, trimmed.
fn code(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect()
}

/// The names under which aws-lc-sys 0.47.0 reads its system-library switch,
/// in the order it reads them: the one with the target's suffix first, then
/// the plain one (`builder/main.rs`, `optional_env_crate_target`). The
/// suffix is that of the one target this tree builds,
/// x86_64-unknown-linux-gnu.
const SYSTEM_SWITCH: [&str; 2] = [
    "AWS_LC_SYS_USE_SYSTEM_x86_64_unknown_linux_gnu",
    "AWS_LC_SYS_USE_SYSTEM",
];

/// aws-lc-sys looks for an AWS-LC installed on the build machine before it
/// compiles its own, unless its system-library switch is 0. The tree's cargo
/// configuration forces 0 under both of the switch's names: the plain name
/// forced alone would lose to a value of the environment under the suffixed
/// one, which the build script reads first. Every build of this tree for its
/// target links the source of the lock.
#[test]
fn the_build_never_links_an_aws_lc_of_the_machine() {
    let config = read(".cargo/config.toml");
    let lines = code(&config);
    let env = lines
        .iter()
        .position(|l| *l == "[env]")
        .expect(".cargo/config.toml has an [env] table");
    let table: Vec<&str> = lines[env + 1..]
        .iter()
        .take_while(|l| !l.starts_with('['))
        .copied()
        .collect();
    for name in SYSTEM_SWITCH {
        let forced = format!(r#"{name} = {{ value = "0", force = true }}"#);
        assert!(
            table.contains(&forced.as_str()),
            "[env] of .cargo/config.toml lacks `{forced}`: {table:?}"
        );
    }
    // Nothing else of this file reaches the library's build script: no other
    // AWS_LC_SYS_ or OPENSSL_ setting, which would choose its builder, its
    // flags or another library.
    for line in &lines {
        let key = line.split('=').next().unwrap_or_default().trim();
        assert!(
            SYSTEM_SWITCH.contains(&key)
                || !(key.starts_with("AWS_LC_SYS_") || key.starts_with("OPENSSL_")),
            ".cargo/config.toml sets {key}"
        );
    }
}

/// The versions of `name` a lock file holds.
fn locked(lock: &str, name: &str) -> Vec<String> {
    let needle = format!("name = \"{name}\"\nversion = \"");
    lock.match_indices(&needle)
        .map(|(at, _)| {
            let rest = &lock[at + needle.len()..];
            rest[..rest.find('"').expect("a closing quote")].to_string()
        })
        .collect()
}

/// Every `Cargo.lock` of the tree, by its path under the root: the root's,
/// and those of the workspaces of their own one or two directories below it.
fn lock_files() -> Vec<String> {
    fn walk(root: &Path, dir: &Path, depth: usize, out: &mut Vec<String>) {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|e| e.expect("entry").path())
            .collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            if p.is_dir() {
                let skip =
                    name.starts_with('.') || ["target", "out", "vendor"].contains(&name.as_str());
                if !skip && depth < 2 {
                    walk(root, &p, depth + 1, out);
                }
            } else if name == "Cargo.lock" {
                out.push(p.strip_prefix(root).unwrap().to_string_lossy().into_owned());
            }
        }
    }
    let root = workspace();
    let mut out = Vec::new();
    walk(&root, &root, 0, &mut out);
    out
}

/// The root's lock holds one aws-lc-rs, one aws-lc-sys, one rustls and one
/// rustls-webpki; every other lock file of the tree that holds one of them
/// holds that version and no other, and at least one other lock does (the
/// fuzz targets'): no build of this tree has another TLS, or another C
/// library under it, than the root's.
#[test]
fn every_lock_file_holds_the_roots_tls_backend() {
    let locks = lock_files();
    assert!(locks.contains(&"Cargo.lock".to_string()), "{locks:?}");
    assert!(locks.contains(&"fuzz/Cargo.lock".to_string()), "{locks:?}");
    let root = read("Cargo.lock");
    for name in ["aws-lc-rs", "aws-lc-sys", "rustls", "rustls-webpki"] {
        let version = locked(&root, name);
        assert_eq!(version.len(), 1, "{name} in Cargo.lock: {version:?}");
        let mut others = 0;
        for other in locks.iter().filter(|l| *l != "Cargo.lock") {
            let theirs = locked(&read(other), name);
            if theirs.is_empty() {
                continue;
            }
            assert_eq!(theirs, version, "{name} in {other}");
            others += 1;
        }
        assert!(
            others >= 1,
            "{name}: no other lock file holds it: {locks:?}"
        );
    }
}

/// x0ne-infer asks rustls for its aws-lc-rs provider and for nothing that
/// would change the lists `tls::provider_for` writes: not the ring provider
/// outside the tests, not `fips`, not the feature that reorders the
/// provider's default groups, not TLS 1.2.
#[test]
fn the_manifest_asks_rustls_for_aws_lc_rs_and_for_ring_in_tests_alone() {
    let manifest = read("x0ne-infer/Cargo.toml");
    let section = |name: &str| -> Vec<&str> {
        let lines = code(&manifest);
        let at = lines
            .iter()
            .position(|l| *l == name)
            .unwrap_or_else(|| panic!("no {name}"));
        lines[at + 1..]
            .iter()
            .take_while(|l| !l.starts_with('['))
            .copied()
            .collect()
    };
    let rustls_of = |lines: &[&str]| -> Vec<String> {
        let line = lines
            .iter()
            .find(|l| l.starts_with("rustls = "))
            .expect("a rustls line");
        assert!(line.contains("default-features = false"), "{line}");
        let features = &line[line.find("features = [").expect("features") + 12..];
        features[..features.find(']').expect("]")]
            .split(',')
            .map(|f| f.trim().trim_matches('"').to_string())
            .collect()
    };
    assert_eq!(
        rustls_of(&section("[dependencies]")),
        ["aws_lc_rs", "std", "logging"]
    );
    assert_eq!(rustls_of(&section("[dev-dependencies]")), ["ring"]);
    for lines in [section("[dependencies]"), section("[dev-dependencies]")] {
        let tokio_rustls = lines
            .iter()
            .find(|l| l.starts_with("tokio-rustls = "))
            .expect("a tokio-rustls line");
        assert!(tokio_rustls.contains("default-features = false"));
        for feature in ["ring", "aws", "fips", "tls12"] {
            assert!(
                !tokio_rustls.contains(&format!("\"{feature}")),
                "{tokio_rustls}"
            );
        }
    }
}

/// Every `.rs` file under `dir`, recursively.
fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            sources(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// No code that a build of x0ne-infer ships names rustls' ring provider: the
/// sources and the examples, each without its test items, wherever they sit
/// (the two ends of before, which the tests build on ring, are under
/// `#[cfg(test)]` in tls.rs). reqwest still builds on ring for its own
/// HTTPS, which is not the attested channel.
#[test]
fn no_shipped_code_names_the_ring_provider() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    sources(&root.join("src"), &mut files);
    sources(&root.join("examples"), &mut files);
    assert!(files.len() > 50, "{} sources read", files.len());
    assert!(files.iter().any(|p| p.ends_with("src/tls.rs")));
    for p in files {
        let name = p.file_name().unwrap().to_string_lossy();
        if name.ends_with("tests.rs") {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        let named = ring_outside_tests(&text);
        assert!(
            named.is_empty(),
            "{} names {named:?} outside its tests",
            p.display()
        );
    }
    // The file that builds the channel does name the provider it is on.
    let tls = std::fs::read_to_string(root.join("src/tls.rs")).unwrap();
    assert!(tls.contains("use rustls::crypto::aws_lc_rs as backend;"));
}

/// The names of rustls' ring provider that `source` gives outside its
/// tests: read without its test items, wherever they sit.
fn ring_outside_tests(source: &str) -> Vec<&'static str> {
    let shipped = shipped_code::without_test_items(source);
    ["crypto::ring", "ring::default_provider", "use ring"]
        .into_iter()
        .filter(|needle| shipped.contains(needle))
        .collect()
}

/// SECURITY: the sweep reads every shipped line of a file, wherever its
/// test items sit: a ring name after a test item in the middle of a file is
/// seen, and one inside a test item is not. A failure is a sweep that stops
/// at the first `#[cfg(test)]`: a test helper put near the top of
/// `cloud_serve.rs` (2026-12-19) took most of its shipped lines out of it.
#[test]
fn a_ring_name_after_a_test_item_in_the_middle_of_a_file_is_seen() {
    let after = "pub fn a() {}\n#[cfg(test)]\nfn helper() {}\nuse ring::rand;\npub fn b() {}\n";
    assert_eq!(ring_outside_tests(after), ["use ring"]);
    let inside = "pub fn a() {}\n#[cfg(test)]\nuse ring::rand;\npub fn b() {}\n";
    assert_eq!(ring_outside_tests(inside), Vec::<&str>::new());
}
