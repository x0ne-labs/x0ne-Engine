//! x0ne-proxy is what a client installs: it links nothing of the gateway
//! (key store, ledger, node admission, GCP), nothing of Stripe, and no crate of x0ne Engine's
//! server.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Every direct dependency of the crate. One more is a decision, taken here.
const DEPENDENCIES: [&str; 13] = [
    "axum",
    "bytes",
    "futures-core",
    "getrandom",
    "reqwest",
    "serde",
    "serde_json",
    "sha2",
    "subtle",
    "tokio",
    "toml",
    "x0ne-sdk",
    "zeroize",
];

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn toml_of(path: &Path) -> toml::Value {
    toml::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn forbidden() -> Vec<String> {
    include_str!("../forbidden-strings.txt")
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_ascii_lowercase)
        .collect()
}

#[test]
fn the_manifest_names_the_known_dependencies_and_no_other() {
    let manifest = toml_of(&manifest_dir().join("Cargo.toml"));
    let got: BTreeSet<&str> = manifest["dependencies"]
        .as_table()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(got, BTreeSet::from(DEPENDENCIES));
    for section in ["build-dependencies", "target"] {
        assert!(
            manifest.get(section).is_none(),
            "[{section}] in the manifest"
        );
    }
}

/// The crates of x0ne Engine's server, in this workspace's lock file: none is reached by the
/// client's end.
const SERVER_CRATES: [&str; 3] = ["x0ne-infer", "x0ne-engine-cloud", "x0ne-cli"];

/// Cargo.lock holds every package of x0ne Engine's workspace: neither the server's crates nor
/// a gateway's are among what x0ne-proxy reaches, directly or through a dependency.
#[test]
fn no_server_or_gateway_crate_is_reachable_from_the_proxy_in_the_lock_file() {
    let lock = toml_of(&manifest_dir().join("../Cargo.lock"));
    let mut deps: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for p in lock["package"].as_array().unwrap() {
        let of = deps.entry(p["name"].as_str().unwrap()).or_default();
        for d in p
            .get("dependencies")
            .and_then(|d| d.as_array())
            .into_iter()
            .flatten()
        {
            // "name" or "name version (source)".
            of.push(d.as_str().unwrap().split(' ').next().unwrap());
        }
    }
    for server in SERVER_CRATES {
        assert!(
            deps.contains_key(server),
            "{server}: not the workspace's lock file"
        );
    }
    let (mut seen, mut todo) = (BTreeSet::new(), vec!["x0ne-proxy"]);
    while let Some(name) = todo.pop() {
        if seen.insert(name) {
            todo.extend(deps.get(name).into_iter().flatten().copied());
        }
    }
    assert!(seen.len() > 20, "the walk found {} packages", seen.len());
    for name in &seen {
        assert!(
            !name.contains("x0ne-service")
                && !name.contains("stripe")
                && !name.starts_with("x0ne-core")
                && !SERVER_CRATES.contains(name),
            "x0ne-proxy reaches {name}"
        );
    }
}

/// The binary this build made, read as bytes: symbols, paths and messages.
#[test]
fn the_binary_holds_no_string_of_the_gateway_or_of_stripe() {
    let bin = std::fs::read(env!("CARGO_BIN_EXE_x0ne-proxy")).unwrap();
    assert!(bin.len() > 1_000_000, "{} bytes: not the binary", bin.len());
    let lower = bin.to_ascii_lowercase();
    let has = |needle: &str| memchr::memmem::find(&lower, needle.as_bytes()).is_some();
    // The scan sees what the binary holds: its own name is in it.
    assert!(
        has("x0ne-proxy: ready"),
        "the scan does not see the binary's own strings"
    );
    let needles = forbidden();
    assert!(needles.len() >= 5, "{needles:?}");
    let found: Vec<&String> = needles.iter().filter(|n| has(n)).collect();
    assert!(found.is_empty(), "in the x0ne-proxy binary: {found:?}");
}

/// The script that builds what is delivered asks cargo for the crate as it is: one build, of
/// this binary, with no feature, so never `dev-node` (the TEST anchors), which is no default
/// feature either. 2026-12-22: the one check on it read the log of a stand-in for the
/// container, which the script's own cargo line never reached.
#[test]
fn the_release_build_asks_cargo_for_no_feature() {
    let script = std::fs::read_to_string(manifest_dir().join("../ci/proxy-build.sh")).unwrap();
    // The commands of cargo, a continued line joined to its first.
    let joined = script.replace("\\\n", " ");
    let commands: Vec<Vec<&str>> = joined
        .lines()
        .map(str::trim)
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split_whitespace().collect::<Vec<&str>>())
        .filter(|words| words.contains(&"cargo"))
        .collect();
    let builds: Vec<&Vec<&str>> = commands
        .iter()
        .filter(|words| words.contains(&"build"))
        .collect();
    assert_eq!(builds.len(), 1, "{commands:?}");
    let build = builds[0];
    assert_eq!(build[..2], ["cargo", "build"], "{build:?}");
    for word in ["--release", "--locked", "--offline"] {
        assert!(build.contains(&word), "{word}: {build:?}");
    }
    for pair in [["-p", "x0ne-proxy"], ["--bin", "x0ne-proxy"]] {
        assert!(build.windows(2).any(|w| w == pair), "{pair:?}: {build:?}");
    }
    // No command of cargo names a feature, and nothing hands the compiler one beside cargo.
    assert!(commands.len() >= 3, "{commands:?}");
    for words in &commands {
        for word in words {
            let feature = word.starts_with("--features")
                || word.starts_with("-F")
                || word.starts_with("--all-features")
                || word.starts_with("--config");
            assert!(!feature, "{word} in {words:?}");
        }
    }
    for never in ["dev-node", "test-anchor", "--cfg", "feature="] {
        assert!(!script.contains(never), "{never} in ci/proxy-build.sh");
    }
    let manifest = toml_of(&manifest_dir().join("Cargo.toml"));
    let features = manifest["features"].as_table().unwrap();
    assert!(features.contains_key("dev-node"));
    assert!(!features.contains_key("default"), "a default feature");
}
