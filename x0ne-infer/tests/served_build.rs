//! The served binary carries no candle: candle is the CPU reference of the
//! tests (`candle-reference`), and no feature a build passes reaches it.
//! The build itself is checked in the GPU VM (`cargo tree`, `nm`, cuobjdump);
//! this is the part a CPU-only `cargo test` can prove, from the manifest.

use std::collections::BTreeSet;
use std::path::Path;

fn manifest() -> toml::Table {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    std::fs::read_to_string(path)
        .expect("Cargo.toml")
        .parse()
        .expect("toml")
}

const CANDLE: [&str; 3] = ["candle-core", "candle-nn", "candle-transformers"];

/// Every feature and `dep:` a list of features turns on, recursively.
fn closure(features: &toml::Table, roots: &[&str]) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut todo: Vec<String> = roots.iter().map(|r| (*r).to_string()).collect();
    while let Some(f) = todo.pop() {
        if !seen.insert(f.clone()) {
            continue;
        }
        if let Some(list) = features.get(&f).and_then(|v| v.as_array()) {
            todo.extend(list.iter().filter_map(|v| v.as_str()).map(String::from));
        }
    }
    seen
}

fn names_candle(item: &str) -> bool {
    item == "candle-reference" || CANDLE.iter().any(|c| item.contains(c))
}

/// A failure means a release build (`cuda`, `nvml`, the default) links
/// candle again, or candle stopped being optional.
#[test]
fn no_feature_of_the_served_build_reaches_candle() {
    let m = manifest();
    let deps = m["dependencies"].as_table().expect("[dependencies]");
    for c in CANDLE {
        assert_eq!(
            deps[c].get("optional").and_then(toml::Value::as_bool),
            Some(true),
            "{c} must be optional"
        );
    }
    let features = m["features"].as_table().expect("[features]");
    let served = closure(features, &["default", "cuda", "nvml"]);
    let reached: Vec<&String> = served.iter().filter(|f| names_candle(f)).collect();
    assert!(reached.is_empty(), "the served build reaches {reached:?}");
    for (name, list) in features {
        let list: Vec<&str> = list
            .as_array()
            .expect("feature list")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        if list.iter().any(|i| i.starts_with("dep:candle")) {
            assert_eq!(name, "candle-reference", "{name} links candle");
        }
    }
}

/// The tests keep candle: the dev-dependency on this crate turns on
/// `candle-reference`, which `cargo build` never sees.
#[test]
fn the_tests_have_the_candle_reference() {
    let m = manifest();
    let me = &m["dev-dependencies"]["x0ne-infer"];
    let on: Vec<&str> = me["features"]
        .as_array()
        .expect("features")
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(on.contains(&"candle-reference"), "{on:?}");
    assert!(cfg!(feature = "candle-reference"));
}

/// The attested server's start-up names no candle: it builds its backend
/// from the registry, whose default is x0ne Core.
#[test]
fn the_server_builds_its_backend_by_the_registry() {
    let main = include_str!("../src/main.rs");
    for word in ["candle_backend", "CandleBackend", "candle_core"] {
        assert!(!main.contains(word), "main.rs names {word}");
    }
    assert_eq!(x0ne_infer::backends::DEFAULT, "core");
}

/// x0ne Core's fault hooks (`Faults`, `fail_zeroings`, `panic_after_reads`: calls that
/// make the driver's next zeroings, stream synchronizations or event records fail, or a
/// request panic) are compiled only with the runtime's `fault-hooks` feature, off by
/// default. No manifest of this repository but the runtime's and the oracle's names that
/// feature; the tests of the copy have it through the oracle's dev-dependency, and
/// x0ne-infer does not depend on the oracle. A build of x0ne-infer with `cuda` that turns
/// it on anyway, from the command line, does not compile: the runtime's `FAULT_HOOKS` says
/// whether a build has the hooks, and `src/core_backend.rs` asserts that it is false.
#[test]
fn no_build_of_the_server_has_the_core_fault_hooks() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let text =
        |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    let table = |p: &str| -> toml::Table { text(p).parse().unwrap_or_else(|e| panic!("{p}: {e}")) };

    let runtime = table("x0ne-core/runtime/Cargo.toml");
    let features = runtime
        .get("features")
        .and_then(toml::Value::as_table)
        .expect("the runtime's [features]");
    let hooks = features
        .get("fault-hooks")
        .and_then(toml::Value::as_array)
        .expect("the runtime's fault-hooks feature");
    assert!(hooks.is_empty(), "fault-hooks turns on {hooks:?}");
    let default = closure(features, &["default"]);
    assert!(
        !default.contains("fault-hooks"),
        "the runtime's default reaches fault-hooks: {default:?}"
    );

    // Every manifest of the tree but the runtime's own and the oracle's: the workspace,
    // its members, x0ne-core's other crates, and any crate outside the workspace.
    let mut manifests = Vec::new();
    let mut dirs = vec![root.clone()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.expect("entry").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if !name.starts_with('.') && !["target", "out", "node_modules"].contains(&name) {
                    dirs.push(path);
                }
            } else if name == "Cargo.toml" {
                manifests.push(path.strip_prefix(&root).expect("under root").to_path_buf());
            }
        }
    }
    let own = [
        Path::new("x0ne-core/runtime/Cargo.toml"),
        Path::new("x0ne-core/oracle/Cargo.toml"),
    ];
    for path in &own {
        assert!(manifests.iter().any(|m| m == path), "no {}", path.display());
    }
    for path in manifests.iter().filter(|m| !own.contains(&m.as_path())) {
        let path = path.to_str().expect("utf-8 path");
        assert!(
            !text(path).contains("fault-hooks"),
            "{path} names fault-hooks"
        );
    }
    for path in [
        "Cargo.toml",
        "x0ne-infer/Cargo.toml",
        "x0ne-core/Cargo.toml",
    ] {
        assert!(manifests.iter().any(|m| m == Path::new(path)), "no {path}");
    }
    assert!(
        !text("x0ne-infer/Cargo.toml").contains("x0ne-core-oracle"),
        "x0ne-infer depends on the oracle"
    );

    let oracle = table("x0ne-core/oracle/Cargo.toml");
    let on: Vec<&str> = oracle["dev-dependencies"]["x0ne-core-runtime"]["features"]
        .as_array()
        .expect("the oracle's features of the runtime")
        .iter()
        .filter_map(toml::Value::as_str)
        .collect();
    assert_eq!(on, ["fault-hooks"], "the tests of the copy");

    // Every hook is declared under the feature: the attributes above it name it.
    let gate = "#[cfg(feature = \"fault-hooks\")]";
    for (file, items) in [
        (
            "x0ne-core/runtime/src/gpu.rs",
            &[
                "pub struct Faults",
                "impl Faults",
                "pub fn faults(",
                "pub fn fail_zeroings(",
            ][..],
        ),
        (
            "x0ne-core/runtime/src/engine.rs",
            &[
                "pub fn faults(",
                "pub fn fail_zeroings(",
                "pub fn panic_after_reads(",
            ][..],
        ),
    ] {
        let source = text(file);
        let lines: Vec<&str> = source.lines().map(str::trim).collect();
        for item in items {
            let at: Vec<usize> = (0..lines.len())
                .filter(|&i| lines[i].starts_with(item))
                .collect();
            assert!(!at.is_empty(), "{file}: no {item}");
            for i in at {
                let attrs = lines[..i]
                    .iter()
                    .rev()
                    .take_while(|l| l.starts_with("#[") || l.starts_with("///"));
                assert!(
                    attrs.clone().any(|l| *l == gate),
                    "{file}:{}: {item} is compiled without fault-hooks",
                    i + 1
                );
            }
        }
    }

    // The assertion that refuses a build of x0ne-infer with the hooks, under the cfg of the
    // code that calls x0ne Core, and the constant it reads.
    let squeezed = |p: &str| -> String { text(p).split_whitespace().collect() };
    assert!(
        squeezed("x0ne-core/runtime/src/lib.rs")
            .contains(r#"pubconstFAULT_HOOKS:bool=cfg!(feature="fault-hooks");"#),
        "the runtime's FAULT_HOOKS"
    );
    assert!(
        squeezed("x0ne-infer/src/core_backend.rs").contains(
            r#"#[cfg(feature="cuda")]const_:()=assert!(!x0ne_core_runtime::FAULT_HOOKS,"#
        ),
        "core_backend.rs does not assert that the build has no fault hooks"
    );
}
