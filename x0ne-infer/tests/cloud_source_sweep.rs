//! No flag, no variable and no fallback sets a trust anchor or skips a check
//! on the attested-channel path (after the Harness's
//! `production_sources()` sweep). The anchors have one constructor per side,
//! `production()`, built from pinned constants; the binaries call it and
//! nothing else; the verification modules read no environment at all.
//!
//! A failure means a new way to point the verifier at another root, service
//! or document appeared. Remove it, or make it test-only.

use std::path::Path;

fn src(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The shipped code: the source without its `#[cfg(test)]` items. Cutting at
/// the first `#[cfg(test)]` lost any code after a test module.
fn shipped(name: &str) -> String {
    without_test_items(&src(name))
}

#[path = "support/shipped_code.rs"]
mod shipped_code;
use shipped_code::{code_mask, without_test_items};

/// The cut keeps shipped code after a test module, and counts only braces
/// that are code. A failure means a sweep reads test code as shipped, or
/// misses shipped code: what the cut at the first `#[cfg(test)]` did.
#[test]
fn the_test_item_cut_keeps_what_follows_and_skips_braces_in_text() {
    let source = r##"pub fn a() {}
#[cfg(test)]
mod tests {
    // }
    const S: &str = "}\"}";
    const R: &str = r#"}"#;
    const C: [char; 3] = ['}', '\'', '\u{7d}'];
    fn f<'a>(x: &'a str) -> &'a str { x }
    /* } /* } */ } */
}
pub fn after() {}
#[cfg(test)]
use std::fmt;
pub struct P {
    #[cfg(test)]
    t: u8,
    pub kept: u8
}
"##;
    assert_eq!(
        without_test_items(source),
        "pub fn a() {}\n\npub fn after() {}\n\npub struct P {\n    \n    pub kept: u8\n}\n"
    );
}

/// The inherent `impl <ty> {` block, to its closing brace at column 0.
fn inherent_impl(body: &str, ty: &str) -> String {
    let start = body
        .find(&format!("impl {ty} {{"))
        .unwrap_or_else(|| panic!("no `impl {ty}`"));
    let rest = &body[start..];
    rest[..rest.find("\n}\n").expect("closing brace")].to_string()
}

/// The functions a block defines, in order.
fn fn_names(block: &str) -> Vec<String> {
    block
        .lines()
        .filter_map(|l| {
            let t = l.trim_start();
            let t = t.strip_prefix("pub ").unwrap_or(t);
            let t = t.strip_prefix("pub(crate) ").unwrap_or(t);
            let t = t.strip_prefix("async ").unwrap_or(t);
            t.strip_prefix("fn ")
                .map(|r| r.split(['(', '<']).next().unwrap_or("").to_string())
        })
        .collect()
}

/// `Self {` literals of a block (not the `-> Self {` of a signature).
fn self_literals(block: &str) -> usize {
    block.matches("Self {").count() - block.matches("-> Self {").count()
}

/// Struct literals of `ty`: `ty {` that is neither a definition, an impl nor
/// a return type (`-> path::ty {`: a type always follows `->`, never a value).
fn literals(body: &str, ty: &str) -> usize {
    let needle = format!("{ty} {{");
    body.match_indices(&needle)
        .filter(|(i, _)| {
            let before = &body[..*i];
            let path =
                before.trim_end_matches(|c: char| c.is_ascii_alphanumeric() || "_:".contains(c));
            !(before.ends_with("struct ")
                || before.ends_with("impl ")
                || before.ends_with("for ")
                || path.ends_with("-> "))
        })
        .count()
}

const VERIFICATION_MODULES: &[&str] = &[
    "remote_verify.rs",
    "attest_v2.rs",
    "tls.rs",
    "gce_endorsement.rs",
    "tdvf.rs",
    "reference.rs",
    "ccel.rs",
    "cloud_serve.rs",
    "e2e_gateway.rs",
    "cloud_config.rs",
    "cloud_config_types.rs",
    "channel_key.rs",
    "local_api.rs",
    "relay.rs",
    "binding.rs",
    "archive_key.rs",
    "openpgp.rs",
    "tlog.rs",
    "transparency.rs",
    "snp.rs",
    "snp_reference.rs",
];

#[test]
fn the_verification_modules_read_no_environment_and_no_arguments() {
    for name in VERIFICATION_MODULES {
        let body = shipped(name);
        for forbidden in [
            "std::env",
            "env::var",
            "option_env!",
            "env::args",
            "args_os",
        ] {
            assert!(
                !body.contains(forbidden),
                "{name} contains {forbidden:?}: anchors and checks must not depend on the caller's environment"
            );
        }
    }
}

/// `term_color` is the lifecycle's `color.rs`, read here from that crate:
/// presentation only, it reads the four color variables and nothing else.
/// The relay passes its decision to `relay.rs` in `Env`, which reads none.
#[test]
fn terminal_colors_read_the_color_variables_only() {
    let lib = src("lib.rs");
    assert!(
        lib.contains("#[path = \"../../x0ne-engine-cloud/src/color.rs\"]\npub mod term_color;"),
        "term_color is no longer the lifecycle's color.rs"
    );
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../x0ne-engine-cloud/src/color.rs");
    let color = std::fs::read_to_string(&path).unwrap();
    let color = &color[..color.find("#[cfg(test)]").unwrap_or(color.len())];
    let reads: Vec<&str> = color
        .lines()
        .filter(|l| {
            [
                "std::env",
                "env::var",
                "option_env!",
                "env::args",
                "args_os",
            ]
            .iter()
            .any(|f| l.contains(f))
        })
        .map(str::trim)
        .collect();
    assert_eq!(
        reads,
        [r#""NO_COLOR" | "CLICOLOR_FORCE" | "CLICOLOR" | "TERM" => std::env::var_os(name),"#]
    );
}

/// `Anchors` (client) and `TdAnchors` (TD) are built by `production()`
/// alone, from the pinned constants, and every caller uses that.
#[test]
fn anchors_are_built_by_production_alone() {
    let client = shipped("remote_verify.rs");
    let block = inherent_impl(&client, "Anchors");
    assert_eq!(
        fn_names(&block),
        ["production", "gce_root_spki_sha256_hex"],
        "impl Anchors grew a constructor"
    );
    assert_eq!(self_literals(&block), 1, "one literal, in production()");
    assert_eq!(
        literals(&client, "Anchors"),
        0,
        "remote_verify.rs builds Anchors outside production()"
    );
    for pinned in [
        "TrustAnchor::intel_production()",
        "crate::nras::NVIDIA_NRAS_GPU_INTERMEDIATE_PINS",
        "crate::gce_endorsement::ROOT_1_DER",
        "crate::tcb::PCS_BASE_URL",
        "crate::gce_endorsement::BUCKET_BASE_URL",
    ] {
        assert!(
            block.contains(pinned),
            "Anchors::production() no longer uses {pinned}"
        );
    }

    let td = shipped("attest_v2.rs");
    let block = inherent_impl(&td, "TdAnchors");
    assert_eq!(
        fn_names(&block),
        ["production"],
        "impl TdAnchors grew a constructor"
    );
    assert_eq!(self_literals(&block), 1);
    assert_eq!(
        literals(&td, "TdAnchors"),
        0,
        "attest_v2.rs builds TdAnchors outside production()"
    );
    assert!(block.contains("TrustAnchor::intel_production()"));
    assert!(block.contains("crate::nras::NVIDIA_NRAS_GPU_INTERMEDIATE_PINS"));

    for name in [
        "main.rs",
        "bin/proxy.rs",
        "relay.rs",
        "cloud_serve.rs",
        "local_api.rs",
        "cloud_config.rs",
    ] {
        let body = shipped(name);
        assert_eq!(
            literals(&body, "Anchors") + literals(&body, "TdAnchors"),
            0,
            "{name} builds anchors by hand"
        );
        for (i, _) in body.match_indices("Anchors::") {
            assert!(
                body[i..].starts_with("Anchors::production()"),
                "{name} reaches anchors other than by production()"
            );
        }
    }
    assert!(shipped("bin/proxy.rs").contains("Anchors::production()"));
    assert!(shipped("main.rs").contains("TdAnchors::production()"));
}

/// `SnpAnchors` (AMD SEV-SNP) is built by `production()` alone, from the AMD
/// KDS certificates and SPKI pins compiled in; no shipped code elsewhere
/// writes one, so a caller can drop a root (tests do) but not add its own.
#[test]
fn snp_anchors_are_built_by_production_alone() {
    let snp = shipped("snp.rs");
    let block = inherent_impl(&snp, "SnpAnchors");
    // A constructor returns Self; anything else must read an existing value.
    for name in fn_names(&block) {
        let at = block.find(&format!("fn {name}(")).expect("fn");
        let sig = &block[at..at + block[at..].find(" {").expect("body")];
        if name == "production" {
            assert!(sig.ends_with("-> Self"), "{sig}");
        } else {
            assert!(
                sig.contains("(&self") && !sig.contains("Self") && !sig.contains("SnpAnchors"),
                "impl SnpAnchors grew a constructor: {sig}"
            );
        }
    }
    assert_eq!(self_literals(&block), 1, "one literal, in production()");
    assert_eq!(
        literals(&snp, "SnpAnchors"),
        0,
        "snp.rs builds SnpAnchors outside production()"
    );
    for pinned in [
        "AMD_ARK_MILAN_SPKI_SHA256_HEX",
        "AMD_ARK_GENOA_SPKI_SHA256_HEX",
        "AMD_ARK_TURIN_SPKI_SHA256_HEX",
        "AMD_ASK_GENOA_SPKI_SHA256_HEX",
        "AMD_ASK_TURIN_SPKI_SHA256_HEX",
        "AMD_ASVK_MILAN_SPKI_SHA256_HEX",
        "AMD_ASVK_GENOA_SPKI_SHA256_HEX",
        "AMD_ASVK_TURIN_SPKI_SHA256_HEX",
        "KDS_BASE_URL",
    ] {
        assert!(
            block.contains(pinned),
            "SnpAnchors::production() no longer uses {pinned}"
        );
    }
    let mut files = Vec::new();
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        "",
        &mut files,
    );
    for name in files.iter().filter(|n| n.as_str() != "snp.rs") {
        let body = shipped(name);
        assert_eq!(
            literals(&body, "SnpAnchors") + literals(&body, "SnpRoot"),
            0,
            "{name} builds SEV-SNP anchors by hand"
        );
        for (i, _) in body.match_indices("SnpAnchors::") {
            assert!(
                body[i..].starts_with("SnpAnchors::production()"),
                "{name} reaches SEV-SNP anchors other than by production()"
            );
        }
    }
}

/// Every `.rs` under `src/`, as a path relative to it.
fn sources(dir: &Path, rel: &str, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = format!("{rel}{}", entry.file_name().to_string_lossy());
        if entry.file_type().unwrap().is_dir() {
            sources(&entry.path(), &format!("{name}/"), out);
        } else if Path::new(&name).extension().is_some_and(|e| e == "rs") {
            out.push(name);
        }
    }
}

/// NRAS pins: two literals in shipped code, Intermediates 004 and 005
/// in `nras.rs`. Throwaway test chains live under `#[cfg(test)]`. The fields
/// are private and no constructor or field write exists: shipped code
/// elsewhere can clone a pin, not build one nor rewrite its digests.
#[test]
fn the_nras_pins_are_built_in_nras_rs_alone() {
    let mut files = Vec::new();
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        "",
        &mut files,
    );
    files.sort();
    let found: Vec<(String, usize)> = files
        .iter()
        .map(|f| (f.clone(), literals(&shipped(f), "NrasIntermediatePin")))
        .filter(|(_, n)| *n > 0)
        .collect();
    assert_eq!(found, [("nras.rs".to_string(), 2)]);
    let nras = shipped("nras.rs");
    for pin in ["004", "005"] {
        for digest in ["CERT", "SPKI"] {
            assert!(nras.contains(&format!(
                "Cow::Borrowed(NVIDIA_NRAS_GPU_INTERMEDIATE_{pin}_{digest}_SHA256_HEX)"
            )));
        }
    }
    let head = "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct NrasIntermediatePin {";
    let def = &nras[nras.find(head).expect("the pin type and its derives")..];
    let def = &def[..def.find("\n}\n").expect("its end")];
    assert!(
        !def.lines()
            .skip(2)
            .any(|l| l.trim_start().starts_with("pub")),
        "a pin field is public:\n{def}"
    );
    let block = inherent_impl(&nras, "NrasIntermediatePin");
    let fields = ["cert_sha256_hex", "spki_sha256_hex", "leaf_signature"];
    assert_eq!(fn_names(&block), fields, "impl NrasIntermediatePin grew");
    assert_eq!(self_literals(&block), 0);
    assert_eq!(nras.matches("impl NrasIntermediatePin").count(), 1);
    assert!(
        !nras.contains("for NrasIntermediatePin"),
        "a trait builds pins"
    );
    for field in fields {
        assert!(
            !nras.contains(&format!(".{field} = ")),
            "nras.rs edits {field}"
        );
    }
}

/// NRAS's claims have one version, `nras::CLAIMS_VERSION`: the TD's request
/// (`nras_client.rs`) and x0ne-sdk's (`attest.rs`) both name it, and no
/// source writes a value of its own. The two said "3.0" each on its own until
/// 2026-12-23; one raised alone leaves the other's evidence refused.
#[test]
fn the_nras_claims_version_has_one_value() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let (mut naming, mut others) = (Vec::new(), Vec::new());
    // Every crate at the root, so that a new one is read without a line here.
    let mut dirs: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("x0ne-") && root.join(n).join("src").is_dir())
        .map(|n| format!("{n}/src"))
        .collect();
    dirs.push("x0ne-infer/examples".into());
    for known in [
        "x0ne-infer/src",
        "x0ne-sdk/src",
        "x0ne-engine-cloud/src",
        "x0ne-cli/src",
        "x0ne-confidential/src",
        "x0ne-ohttp/src",
        "x0ne-proxy/src",
    ] {
        assert!(dirs.iter().any(|d| d == known), "{known}");
    }
    for dir in &dirs {
        let mut files = Vec::new();
        sources(&root.join(dir), "", &mut files);
        assert!(!files.is_empty(), "{dir}");
        for f in files {
            let body = std::fs::read_to_string(root.join(dir).join(&f)).unwrap();
            for line in without_test_items(&body).lines().map(str::trim) {
                if line.starts_with("//") || !line.contains("claims_version") {
                    continue;
                }
                if line.contains("crate::nras::CLAIMS_VERSION") {
                    naming.push(format!("{dir}/{f}"));
                } else {
                    others.push(format!("{dir}/{f}: {line}"));
                }
            }
        }
    }
    assert_eq!(
        others,
        ["x0ne-infer/src/nras_client.rs: pub claims_version: String,"],
        "a claims version that is not nras::CLAIMS_VERSION"
    );
    for builder in ["x0ne-infer/src/nras_client.rs", "x0ne-sdk/src/attest.rs"] {
        let named = naming.iter().filter(|f| *f == builder).count();
        assert_eq!(named, 1, "{builder}");
    }
    let nras = shipped("nras.rs");
    let defined: Vec<&str> = nras
        .lines()
        .filter(|l| l.contains("CLAIMS_VERSION: "))
        .collect();
    assert_eq!(defined, ["pub const CLAIMS_VERSION: &str = \"4.0\";"]);
    let js = std::fs::read_to_string(root.join("x0ne-sdk/js/x0ne-sdk.mjs")).unwrap();
    assert!(
        !js.contains("claims_version"),
        "the wasm builds the request"
    );
}

/// The cfg under which `nras.rs` builds a bench's pin (`throwaway_pin`) is
/// set by x0ne-sdk's build script, for its `test-anchor` feature, and by
/// nothing else: no other build script, no cargo config, no Makefile or CI
/// script passes it in `RUSTFLAGS`.
#[test]
fn the_test_anchor_cfg_is_set_by_the_sdks_test_anchor_feature_alone() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_default();
    let build = read("x0ne-sdk/build.rs");
    let emit = "println!(\"cargo::rustc-cfg=x0ne_sdk_test_anchor\");";
    assert_eq!(build.matches("rustc-cfg=x0ne_sdk_test_anchor").count(), 1);
    let gate = "if std::env::var_os(\"CARGO_FEATURE_TEST_ANCHOR\").is_some() {\n        ";
    assert!(
        build.contains(&format!("{gate}{emit}")),
        "the emit lost its gate"
    );
    let manifest = read("x0ne-sdk/Cargo.toml");
    assert!(!manifest.contains("default = [\"test-anchor\"]"));
    let mut places: Vec<String> = [
        ".cargo/config.toml",
        ".cargo/config",
        "Makefile",
        "ci/ci.sh",
        "ci/inside.sh",
        "scripts/sdk-wasm.sh",
        "scripts/e2e-local.sh",
    ]
    .map(String::from)
    .to_vec();
    for crate_dir in std::fs::read_dir(&root).unwrap().flatten() {
        let name = crate_dir.file_name().to_string_lossy().to_string();
        if name != "x0ne-sdk" && crate_dir.path().join("build.rs").is_file() {
            places.push(format!("{name}/build.rs"));
        }
    }
    let elsewhere: Vec<&String> = places
        .iter()
        .filter(|p| read(p).contains("x0ne_sdk_test_anchor"))
        .collect();
    assert!(elsewhere.is_empty(), "set elsewhere: {elsewhere:?}");
    let nras = src("nras.rs");
    assert_eq!(nras.matches("#[cfg(x0ne_sdk_test_anchor)]").count(), 1);
    assert!(nras.contains("#[cfg(x0ne_sdk_test_anchor)]\npub fn throwaway_pin("));
}

/// The relay binary takes no flag that names a URL, a root, a service or a
/// skip, and reads only the three directory variables.
#[test]
fn the_relay_binary_offers_no_way_to_repoint_or_skip_the_verdict() {
    let body = shipped("bin/proxy.rs");
    let flags: Vec<&str> = body
        .lines()
        .flat_map(|l| l.split('"'))
        .filter(|w| w.starts_with("--"))
        .collect();
    assert!(flags.len() >= 9, "the flag list moved: {flags:?}");
    for flag in &flags {
        for forbidden in [
            "url", "pcs", "nras", "bucket", "anchor", "root", "insecure", "skip", "verify",
            "allow", "dev", "trust",
        ] {
            assert!(
                !flag.contains(forbidden),
                "flag {flag:?} looks like a way around the verdict"
            );
        }
    }
    for line in body.lines().filter(|l| l.contains("env::var")) {
        assert!(
            ["XDG_RUNTIME_DIR", "XDG_STATE_HOME", "\"HOME\""]
                .iter()
                .any(|v| line.contains(v)),
            "proxy.rs reads an environment variable that is not a directory: {line}"
        );
    }
    let relay = shipped("relay.rs").to_lowercase();
    for forbidden in [
        "dev_mode",
        "insecure",
        "skip_verif",
        "no_verify",
        "allow_unverified",
        "unattested",
    ] {
        assert!(!relay.contains(forbidden), "relay.rs mentions {forbidden}");
    }
}

/// The TD side: the cloud branch of `main.rs` uses the production anchors
/// (`td_anchors`, the one function that returns them: `production()`, the
/// root CRL's URL and the egress of the command line; `run_cloud` writes to
/// none of their fields), refuses the environment key and the operator pins,
/// and serves only through `cloud_serve::serve_tls` behind mutual TLS.
#[test]
fn the_td_side_has_no_development_fallback() {
    let main = shipped("main.rs");
    let cloud = &main[main.find("async fn run_cloud(").expect("run_cloud")..];
    let cloud = &cloud[..cloud.find("\n}\n").unwrap() + 3];
    assert!(cloud.contains("let anchors = td_anchors(args);"));
    let anchors = &main[main.find("\nfn td_anchors(").expect("fn td_anchors")..];
    let anchors = &anchors[..anchors.find("\n}\n").unwrap() + 3];
    assert!(anchors.contains("let mut anchors = x0ne_infer::attest_v2::TdAnchors::production();"));
    let set: Vec<&str> = anchors
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("anchors."))
        .collect();
    assert_eq!(
        set,
        [
            "anchors.root_crl_url.clone_from(&args.root_crl_url);",
            "anchors.egress = egress(args);"
        ],
        "td_anchors changes nothing of production() but where the calls go"
    );
    // One function returns the TD's anchors, and run_cloud changes nothing of
    // what it returned.
    assert_eq!(
        main.matches("-> x0ne_infer::attest_v2::TdAnchors").count(),
        1,
        "main.rs: one function returns TdAnchors"
    );
    assert!(anchors.contains("-> x0ne_infer::attest_v2::TdAnchors {"));
    let writes: Vec<&str> = cloud
        .lines()
        .map(str::trim)
        .filter(|l| {
            let Some(rest) = l.strip_prefix("anchors.") else {
                return false;
            };
            // `anchors.<path> = ..` or `anchors.<path>.clone_from(..)`.
            let path: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || "_.".contains(*c))
                .collect();
            let after = rest[path.len()..].trim_start();
            path == "clone_from"
                || path.ends_with(".clone_from")
                || (after.starts_with('=') && !after.starts_with("=="))
        })
        .collect();
    assert!(
        writes.is_empty(),
        "run_cloud writes to its anchors: {writes:?}"
    );
    assert!(
        !cloud.contains("let mut anchors"),
        "run_cloud takes td_anchors as returned"
    );
    assert!(
        cloud.contains("broker.0.is_some()"),
        "the environment key is refused in cloud mode"
    );
    assert!(cloud.contains("cloud_serve::serve_tls("));
    assert!(
        !cloud.contains("serve_with("),
        "cloud mode never falls back to the plain listener"
    );
    // `server_config_with` is `server_config` with the operator's key
    // exchange (`--tls-key-exchange`): the same verifier, one client SPKI.
    assert!(
        cloud.contains("tls::server_config_with("),
        "mutual TLS is mandatory"
    );
    assert!(
        cloud.contains("args.tls_key_exchange"),
        "the listener takes the key exchange the operator named"
    );
    for flag in [
        "expect_measurement",
        "measurements",
        "expected_model_digest",
    ] {
        assert!(
            cloud.contains(&format!("args.{flag}")),
            "cloud mode must refuse --{flag}"
        );
    }
    let serve = shipped("cloud_serve.rs");
    assert!(serve.contains(".route(\"/v2/attestation\", get(attestation))"));
    assert!(serve.contains(".route(\"/v2/key\", post(key))"));
    assert!(serve.contains(".route(\"/v2/ready\", get(ready))"));
    // SECURITY: the chat is behind `admit` either way. With a batch, its
    // lanes: `chat_on_edges` takes the request's arrival before its body is
    // read, and the body is read and parsed from the tick edge after it, in
    // its turn (`server::chat_in_turn`). Without: `chat`, its body parsed by
    // axum's extractor before it, as ever. The route is chosen in one
    // place, by `v1_on_edges`: whether the engine the config names has
    // lanes, the lanes `load` gives the lease of that same engine
    // (under the scope `sealed_caller` as under `client`).
    assert!(serve.contains(".route(\"/v1/chat/completions\", v1.layer(admitted))"));
    let flat = |s: &str| s.split_whitespace().collect::<String>();
    assert!(flat(&serve).contains(
        "letv1=ifv1_on_edges(&state.config.config){post(chat_on_edges)}else{post(chat)};"
    ));
    assert_eq!(serve.matches("post(chat_on_edges)").count(), 1);
    assert_eq!(serve.matches("post(chat)").count(), 1);
    assert!(
        flat(&serve).contains(
            "pub(crate)fnv1_on_edges(config:&crate::cloud_config::CloudConfig)->bool{\
             crate::core_backend::CoreEngine::of(config.batch.as_ref()).lanes().is_some()}"
        ),
        "v1_on_edges is not the lanes of the engine the config names"
    );
    assert!(
        flat(&serve).contains(
            "letengine=crate::core_backend::CoreEngine::of(st.config.config.batch.as_ref());"
        ) && flat(&serve).contains(
            "letlease=matchengine.lanes(){Some(lanes)=>lease.with_lanes(lanes),None=>lease,};"
        ),
        "the lease's lanes are not those of the engine the config names"
    );
    let on_edges = &serve[serve
        .find("async fn chat_on_edges(")
        .expect("chat_on_edges")..];
    let on_edges = flat(&on_edges[..on_edges.find("\n}\n").unwrap()]);
    assert!(
        on_edges.contains("Ok(server)ifserver.lease.on_edges()=>{")
            && on_edges.contains("crate::server::chat_in_turn(server,slot,request,&st.model.name,"),
        "{on_edges}"
    );
    let server_rs = shipped("server.rs");
    let in_turn = &server_rs[server_rs
        .find("pub(crate) async fn chat_in_turn(")
        .expect("chat_in_turn")..];
    let in_turn = &in_turn[..in_turn.find("\n}\n").unwrap()];
    let at = |s: &str| {
        in_turn
            .find(s)
            .unwrap_or_else(|| panic!("chat_in_turn: {s}"))
    };
    let edge = "tokio::time::sleep_until(state.lease.next_edge(arrived)).await;";
    assert!(at("let arrived = tokio::time::Instant::now();") < at(edge));
    assert!(at(edge) < at("from_request(request, &())"));
    assert!(at("from_request(request, &())") < at("chat_answer("));
    assert!(at("Route::Chat,") < at("Some(arrived),"));
    assert!(serve.contains(".route(\"/v2/attestation/session\", get(session_attestation))"));
    assert!(serve.contains(".route(\"/v2/model-key/recipient\", get(model_key_recipient))"));
    assert!(serve.contains(".route(\"/v2/model-key\", post(model_key))"));
    assert!(serve.contains(".route(\"/v2/e2e/key\", get(e2e_key))"));
    // SECURITY: the e2e chat takes a queue place, and reads at most the
    // largest request the SDK seals, a chunked one; a whole one is held to
    // the whole path's largest in the handler, before it is opened.
    let chat_route = &serve[serve.find("\"/v2/e2e/chat\",").expect("the e2e chat route")..];
    let chat_route: String = chat_route[..chat_route.find(".route(").unwrap()]
        .split_whitespace()
        .collect();
    assert!(chat_route.starts_with("\"/v2/e2e/chat\",post(e2e_chat)"));
    let admitted = chat_route
        .find(".layer::<_,std::convert::Infallible>(admitted.clone())")
        .expect("a queue place");
    let limit = chat_route
        .find("DefaultBodyLimit::max(x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST")
        .unwrap_or_else(|| panic!("the SDK's largest sealed request, explicitly: {chat_route}"));
    // Outside the queue place, which reads a busy request's body up to it.
    assert!(
        limit > admitted,
        "the body limit is layered outside the queue place: {chat_route}"
    );
    let e2e_chat = &serve[serve.find("async fn e2e_chat(").expect("e2e_chat")..];
    let e2e_chat: String = e2e_chat[..e2e_chat.find("\n}\n").unwrap()]
        .split_whitespace()
        .collect();
    assert!(
        e2e_chat.contains("letlargest=ifwhole{x0ne_sdk::e2e::MAX_SEALED_REQUEST}")
            && e2e_chat.contains("Ok(b)if(whole||chunked)&&b.len()<=largest=>b,"),
        "a whole request past the whole path's largest is refused unopened"
    );
    assert_eq!(
        serve.matches(".route(").count(),
        9,
        "nine routes, nothing else before the key"
    );
    // SECURITY: the e2e key quote's report_data is this boot's OHTTP key, the
    // caller's nonce and this boot's binding (receipt key, boot nonce, TLS
    // key, config digest) under the e2e label, never chosen bytes (step 4 of
    // docs/sdk-e2e.md); on a GPU-attested session, over the GPUs' evidence too, read
    // for the e2e GPU nonce, and a document without it is never served
    // there. It passes the session quote's gate; neither e2e route
    // serves before the model is ready, but for the key document of a
    // sealed session awaiting its owner's key (`awaits_model_key`).
    let e2e_key = &serve[serve.find("async fn e2e_key(").expect("e2e_key")..];
    let e2e_key = &e2e_key[..e2e_key.find("\n}\n").unwrap()];
    assert!(e2e_key.contains("None => td.e2e.report_data(&nonce),"));
    assert!(
        !e2e_key.contains("receipt_key"),
        "the gateway's boot binding names it"
    );
    assert!(e2e_key.contains("let gpu = st.config.config.gpu_required();"));
    assert!(e2e_key.contains("let gpus = if gpu {"));
    assert!(e2e_key.contains(".gpu_evidence(&td.e2e.gpu_nonce(&nonce))"));
    assert!(e2e_key.contains(".report_data_gpu(&nonce, gpus)"));
    assert_eq!(e2e_key.matches(".gpu_evidence(").count(), 1);
    assert_eq!(e2e_key.matches(".tdx(").count(), 1);
    assert!(e2e_key.contains("source.tdx(&report_data, now).map(|c| (c, gpus))"));
    // SECURITY: NVML before the lock session quotes share, the quote under
    // it (review of 2026-10-27, finding 1).
    let at = |needle: &str| e2e_key.find(needle).expect(needle);
    assert!(at(".gpu_evidence(") < at("CHALLENGE_LOCK"));
    assert!(at(".report_data_gpu(") < at("CHALLENGE_LOCK"));
    assert!(at("CHALLENGE_LOCK") < at(".tdx("));
    assert!(e2e_key.contains("Some(gpus) => st.e2e.document_gpu(quote, &ccel, gpus),"));
    assert!(e2e_key.contains("None => st.e2e.document(quote, &ccel),"));
    assert_eq!(
        e2e_key
            .find("st.e2e_quotes.admit(")
            .map(|i| i < e2e_key.find(".tdx(").unwrap()),
        Some(true),
        "every e2e key quote passes its own quote gate first"
    );
    assert!(
        !e2e_key.contains("st.quotes."),
        "not the session quotes' bucket"
    );
    for route in [e2e_key, {
        let chat = &serve[serve.find("async fn e2e_chat(").expect("e2e_chat")..];
        &chat[..chat.find("\n}\n").unwrap()]
    }] {
        assert!(route.contains("st.serving_state()"), "ready first");
    }
    let gateway = shipped("e2e_gateway.rs");
    assert!(
        gateway.contains("e2e::key_binding(\n            &self.key_config(),\n            nonce,\n            &self.boot.session_pubkey,\n            &self.sdk_boot(),\n        )"),
        "the e2e report_data is the SDK's key binding, over this boot's binding"
    );
    assert!(
        gateway.contains("e2e::gpu_nonce(&self.key_config(), nonce, &self.boot.session_pubkey)")
    );
    assert!(gateway.contains("Ok(e2e::key_binding_gpu(\n            &self.key_config(),\n            nonce,\n            &self.boot.session_pubkey,\n            &self.sdk_boot(),\n            &views,\n        ))"));
    // The document carries the bytes the boot binding names, checked once.
    assert!(
        gateway.contains("if crate::cloud_config::sha256(session_config) != boot.config_sha256 {")
    );
    assert!(gateway.contains("session_config_b64: b64(&self.session_config),"));
    // SECURITY: the sealed chat is the attested chat handler, with its
    // padding, cadence and receipts, its panics contained: no other
    // answer path, no `chat_as` that unwinds.
    // SECURITY: the gateway's private scalar lives in `SecretBytes`, as the
    // model key's recipient key; its seed is read into memory wiped on drop.
    assert!(
        gateway.contains("Gateway::from_seed_held_by(seed, ")
            && gateway.contains("SecretBytes::from_slice("),
        "the OHTTP key in SecretBytes"
    );
    let main = shipped("main.rs");
    assert!(!main.contains("E2e::from_seed(&zeroize::Zeroizing::new(urandom32()))"));
    // SECURITY: the gateway names the binding the boot quote binds, and the
    // config bytes the TD serves under, never others.
    let at = |needle: &str| main.find(needle).expect(needle);
    assert!(
        at("let binding =\n        x0ne_infer::binding::BindingV2::of(&identity, tls_identity.spki_sha256(), loaded.sha256);")
            < at("x0ne_infer::e2e_gateway::E2e::from_seed(&seed, binding, &loaded.bytes)")
    );
    assert_eq!(main.matches("E2e::from_seed(").count(), 1);
    let answer = &gateway[gateway.find("pub async fn answer(").expect("answer")..];
    let answer = &answer[..answer.find("\n}\n").unwrap()];
    // With its arrival, which lanes start its turn from: the contained
    // chat handler still, under the sealed route and the contained panic.
    assert_eq!(
        answer
            .matches("crate::server::chat_contained_from(")
            .count(),
        1
    );
    assert!(!answer.contains("chat_as("), "a panic would leave in clear");
    let server = shipped("server.rs");
    let from = &server[server
        .find("pub(crate) async fn chat_contained_from(")
        .expect("chat_contained_from")..];
    let from = &from[..from.find("\n}\n").unwrap()];
    assert!(
        from.contains("chat_answer(")
            && from.contains("crate::stream::INTERNAL,")
            && from.contains("Route::Sealed,"),
        "{from}"
    );
    assert!(answer.contains("tokio::spawn("), "the answer's own task");
    // SECURITY: the recipient quote's report_data is the boot binding, the
    // boot's X25519 key and the relay's nonce under the model-key domain:
    // the nonce is never quoted as chosen bytes.
    let recipient = &serve[serve
        .find("async fn model_key_recipient(")
        .expect("model_key_recipient")..];
    let recipient = &recipient[..recipient.find("\n}\n").unwrap()];
    assert!(
        recipient.contains("crate::model_key::RecipientBinding::of(&st.binding, nonce, kem_pk)")
    );
    assert!(recipient.contains("let report_data = binding.tdx_report_data();"));
    assert!(
        recipient.contains("MAX_RECIPIENT_QUOTES"),
        "recipient quotes are bounded"
    );
    // A public session takes no model key, a sealed one no random key.
    let model_key = &serve[serve.find("async fn model_key(").expect("model_key")..];
    assert!(model_key.contains("if !st.config.config.is_sealed()"));
    let key = &serve[serve.find("async fn key(").expect("key")..];
    assert!(key[..key.find("\n}\n").unwrap()].contains("if st.config.config.is_sealed()"));
    // SECURITY: the session quote's report_data comes from the connection,
    // never from the request (an oracle would let a relay ask for its own).
    let session = &serve[serve
        .find("async fn session_attestation(")
        .expect("session_attestation")..];
    let signature = &session[..session.find(") -> Response").unwrap()];
    for extractor in ["Query", "Json", "Bytes", "Path", "body", "HeaderMap"] {
        assert!(
            !signature.contains(extractor),
            "the session route reads {extractor} from the request"
        );
    }
    let body = &session[..session.find("\n}\n").unwrap()];
    assert!(
        body.contains("BindingV3::of(&st.binding, exporter).tdx_report_data()"),
        "report_data is the boot binding and this connection's exporter, nothing else"
    );
    assert_eq!(
        body.find("st.quotes.admit(")
            .map(|i| i < body.find(".tdx(").unwrap()),
        Some(true),
        "every session quote passes the quote gate first"
    );
    assert!(
        serve.contains("Phase::Ready(s) => s.clone()"),
        "chat serves only in Ready"
    );
    let tls = shipped("tls.rs");
    assert!(tls.contains("TLS13"), "TLS 1.3 only");
    assert!(!tls.contains("TLS12"), "TLS 1.2 must not be offered");
    assert!(
        !tls.contains("allow_unauthenticated"),
        "a client certificate is mandatory"
    );
    // One connection = one full handshake: no resumption, no 0-RTT, both ends.
    for line in [
        "config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});",
        "config.send_tls13_tickets = 0;",
        "config.max_early_data_size = 0;",
        "config.resumption = rustls::client::Resumption::disabled();",
        "config.enable_early_data = false;",
    ] {
        assert!(tls.contains(line), "tls.rs lost `{line}`");
    }
}

/// Every refusal code the client verifier returns is in the documented list
/// below, and the relay binary documents the ones it adds.
#[test]
fn every_client_refusal_code_is_documented() {
    let body = shipped("remote_verify.rs");
    // 70: the TD refused to quote a model key recipient (`/v2/model-key/recipient`).
    let documented = [65, 66, 70, 75, 76, 77, 87, 88, 89];
    let mut seen = Vec::new();
    for (i, _) in body.match_indices("refuse(") {
        let rest = &body[i + 7..];
        let Some(end) = rest.find(',') else { continue };
        if let Ok(code) = rest[..end].trim().parse::<i32>() {
            assert!(
                documented.contains(&code),
                "refuse({code}) is not a documented code"
            );
            seen.push(code);
        }
    }
    for code in [65, 75, 76, 77, 87, 88, 89] {
        assert!(
            seen.contains(&code),
            "the verifier never refuses with {code}"
        );
    }
    let proxy = src("bin/proxy.rs");
    let header = &proxy[..proxy.find("use ").unwrap()];
    for code in ["87", "88", "89", "97", "98", "99", "100", "102"] {
        assert!(
            header.contains(code),
            "proxy.rs header must document exit {code}"
        );
    }
}

/// The transparency log is pinned as the archive key is: `RELEASE`, the
/// TEST log in debug builds with `test-archive-key` only, no other
/// constructor, and the test writer never in a build without the feature.
#[test]
fn the_transparency_log_is_pinned_and_the_test_log_never_ships() {
    let t = shipped("transparency.rs");
    let production = &t[t.find("pub fn production()").expect("production()")..];
    let production = &production[..production.find("\n    }\n").expect("end of production()")];
    let cfgs: Vec<&str> = production
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("#[cfg"))
        .collect();
    assert_eq!(
        cfgs,
        [
            "#[cfg(all(feature = \"test-archive-key\", debug_assertions))]",
            "#[cfg(not(all(feature = \"test-archive-key\", debug_assertions)))]",
        ],
        "production() picks the TEST log in debug builds with the feature only"
    );
    let test_branch = &production[production.find(cfgs[0]).unwrap()..];
    let test_branch = &test_branch[..test_branch.find(cfgs[1]).unwrap()];
    assert!(test_branch.contains("test_log::policy()"), "{test_branch}");
    let release_branch = &production[production.find(cfgs[1]).unwrap()..];
    assert!(
        release_branch.contains("&RELEASE") && !release_branch.contains("test_log"),
        "{release_branch}"
    );
    assert_eq!(
        fn_names(&inherent_impl(&t, "Anchor")),
        ["production", "policy"],
        "impl Anchor grew a constructor"
    );
    assert!(t.contains("pub const RELEASE: Option<Pin>"));
    assert!(
        t.contains("#[cfg(any(test, feature = \"test-archive-key\"))]\npub mod test_log"),
        "the TEST log writer is compiled without the feature"
    );
    // The reader of a pinned log follows no redirect and speaks plain http
    // to the loopback alone; the pin itself must be https, by the one
    // rule of a location (`pinned`, `https_location`).
    assert!(t.contains(".redirect(reqwest::redirect::Policy::none())"));
    assert!(t.contains(".https_only(!loopback)"));
    assert!(t.contains("https_location(pin.tiles).map_err("));
    assert!(t.contains("let Some(rest) = url.strip_prefix(\"https://\") else {"));
}

/// Shipped Rust sources under `dir`, relative to the workspace, sorted:
/// each without its test items, wherever they sit.
fn rust_files(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            rust_files(&path, root, out);
        } else if path.extension().is_some_and(|x| x == "rs") {
            let text = std::fs::read_to_string(&path).unwrap();
            let shipped = without_test_items(&text);
            let rel = path.strip_prefix(root).unwrap().display().to_string();
            out.push((rel, shipped));
        }
    }
}

/// What a source does when it reaches a machine over SSH, or hands the
/// job to the cloud CLI (which terminates in the guest OS, outside the
/// attested channel).
fn reaches_ssh(body: &str) -> bool {
    body.contains("\"ssh\"")
        || body.contains("compute ssh")
        || body.contains("Command::new(\"ssh")
        || body.contains("\"scp\"")
        || body.contains("Command::new(\"gcloud")
}

/// SECURITY: the sweeps over whole directories (`rust_files`) read every
/// shipped line of a file, wherever its test items sit: a shipped line that
/// reaches SSH after a test item in the middle of a file is seen, and one
/// inside a test item is not. A failure is a sweep that stops at the first
/// `#[cfg(test)]`: a test helper put near the top of `cloud_serve.rs`
/// (2026-12-19) took most of its shipped lines out of every such sweep.
#[test]
fn a_shipped_line_after_a_test_item_in_the_middle_of_a_file_is_swept() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sweep-mid-file-test-item");
    let dir = root.join("src");
    std::fs::create_dir_all(&dir).unwrap();
    let after = "pub fn a() {}\n#[cfg(test)]\nfn helper() {}\n\
                 pub fn b() { let _ = std::process::Command::new(\"ssh\"); }\n";
    let inside = "pub fn a() {}\n#[cfg(test)]\n\
                  fn helper() { let _ = std::process::Command::new(\"ssh\"); }\n";
    std::fs::write(dir.join("after.rs"), after).unwrap();
    std::fs::write(dir.join("inside.rs"), inside).unwrap();
    let mut files = Vec::new();
    rust_files(&dir, &root, &mut files);
    let swept: Vec<(&str, bool)> = files
        .iter()
        .map(|(rel, body)| (rel.as_str(), reaches_ssh(body)))
        .collect();
    assert_eq!(swept, [("src/after.rs", true), ("src/inside.rs", false)]);
}

/// SECURITY (downgrade to SSH): nothing on the attested path can reach the
/// TD over SSH. The SSH demonstration client left with the lab on 2026-11-04:
/// the list stays empty, and neither its name nor its old one comes back.
#[test]
fn no_ssh_on_the_shipped_path() {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir.parent().unwrap();
    let mut files = Vec::new();
    rust_files(&crate_dir.join("src"), root, &mut files);
    rust_files(
        &root.join("x0ne-engine-cloud").join("src"),
        root,
        &mut files,
    );
    assert!(
        files.len() > 40,
        "the sweep reads the sources: {}",
        files.len()
    );
    let ssh: Vec<&str> = files
        .iter()
        .filter(|(_, body)| reaches_ssh(body))
        .map(|(name, _)| name.as_str())
        .collect();
    assert!(ssh.is_empty(), "{ssh:?} reach SSH or the cloud CLI");
    for (name, body) in &files {
        assert!(
            !body.contains(&format!("\"{SSH_CLIENT_BIN}\"")) && !body.contains("\"bin/ssh_chat"),
            "{name} reaches the SSH demonstration client"
        );
    }
    let bins = workspace_bins(root);
    for gone in [SSH_CLIENT_BIN, "x0ne-infer-chat"] {
        assert!(!bins.contains_key(gone), "[[bin]] {gone} is back");
    }
}

/// The SSH demonstration client, removed with the lab on 2026-11-04.
const SSH_CLIENT_BIN: &str = "x0ne-infer-ssh-chat";

/// The client side of the attested path, which reaches the TD only through
/// the relay (`x0ne-engine cloud` starts the relay; the relay holds the
/// questions): what the client package (`ci/deb/x0ne-engine.ctl`), the .deb
/// build and the release archive ship. The TD's server has no use on a client
/// machine (2026-10-30); `x0ne-infer` ships in the CVM image only, built with
/// `cuda nvml` (x0ne-OS `scripts/pkg-infer-cuda.sh`, 2026-11-04). The front `x0ne`
/// ships with them: it replaces itself with the `x0ne-engine` next to it.
const CLIENT_CTL: &str = "ci/deb/x0ne-engine.ctl";
const DEB_BUILD: &str = "ci/inside-deb.sh";
const CLIENT_BINS: [&str; 4] = [
    "x0ne",
    "x0ne-engine",
    "x0ne-engine-cloud",
    "x0ne-engine-proxy",
];
const SERVER_BIN: &str = "x0ne-infer";

/// `[[bin]]` name → (`path`, `required-features`) across the workspace crates
/// that define binaries.
fn workspace_bins(root: &Path) -> std::collections::BTreeMap<String, (String, Vec<String>)> {
    let mut bins = std::collections::BTreeMap::new();
    for krate in ["x0ne-infer", "x0ne-engine-cloud", "x0ne-cli"] {
        let manifest = root.join(krate).join("Cargo.toml");
        let text = std::fs::read_to_string(&manifest).unwrap();
        let table: toml::Table = text.parse().unwrap();
        for bin in table["bin"].as_array().unwrap() {
            let name = bin["name"].as_str().unwrap().to_string();
            let path = format!("{krate}/{}", bin["path"].as_str().unwrap());
            let features = bin
                .get("required-features")
                .and_then(|f| f.as_array())
                .map(|a| a.iter().map(|v| v.as_str().unwrap().to_string()).collect())
                .unwrap_or_default();
            assert!(bins.insert(name, (path, features)).is_none());
        }
    }
    bins
}

/// The binary names a packaging text lists: `out/<name>` on its `cp` lines,
/// `--bin <name>` on its build lines, `/out/bin/<name> /usr/bin/` in a
/// control file's `Files:`.
fn listed_binaries(text: &str) -> std::collections::BTreeSet<String> {
    let mut names = std::collections::BTreeSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.starts_with('#') {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        for (i, word) in words.iter().enumerate() {
            if line.starts_with("cp ") {
                // `out/<binary>`; the SBOMs (`out/*.cdx.json`) are files, not binaries.
                if let Some(name) = word.strip_prefix("out/") {
                    if !name.contains(['*', '.']) {
                        names.insert(name.trim_matches('"').to_string());
                    }
                }
            }
            if words.get(i + 1) == Some(&"/usr/bin/") {
                if let Some(name) = word.strip_prefix("/out/bin/") {
                    names.insert(name.to_string());
                }
            }
            if *word == "--bin" {
                if let Some(name) = words.get(i + 1) {
                    names.insert(name.to_string());
                }
            }
        }
    }
    names
}

/// SECURITY (downgrade to SSH): the release archive, its SBOM build, the .deb
/// build list and the client package (the `Files:` of its control file) ship
/// the client side of the attested path without the server, no binary whose
/// source reaches SSH or the cloud CLI, and no binary that needs a feature. A failure means a
/// packaging list grew a binary that bypasses the attested channel, or lost
/// one the path needs.
#[test]
fn the_release_ships_the_attested_path_and_nothing_that_reaches_ssh() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let bins = workspace_bins(root);
    let lists = [
        ".github/workflows/release.yml",
        "scripts/sbom.sh",
        DEB_BUILD,
        CLIENT_CTL,
    ];
    for list in lists {
        let text = std::fs::read_to_string(root.join(list))
            .unwrap_or_else(|e| panic!("{list} is missing: {e}"));
        let shipped = listed_binaries(&text);
        assert!(
            !shipped.contains(SSH_CLIENT_BIN),
            "{list} ships {SSH_CLIENT_BIN}"
        );
        for name in &shipped {
            let (path, features) = bins
                .get(name)
                .unwrap_or_else(|| panic!("{list} ships {name}, which no [[bin]] defines"));
            let body = std::fs::read_to_string(root.join(path)).unwrap();
            assert!(
                !reaches_ssh(&body),
                "{list} ships {name} ({path}), which reaches SSH"
            );
            assert!(
                features.is_empty(),
                "{list} ships {name}, which needs the features {features:?}"
            );
            assert!(
                !body.contains(&format!("\"{SSH_CLIENT_BIN}\""))
                    && !body.contains("\"bin/ssh_chat"),
                "{list} ships {name}, which reaches the SSH demonstration client"
            );
        }
        for name in CLIENT_BINS {
            assert!(shipped.contains(name), "{list} does not ship {name}");
        }
        assert!(
            !shipped.contains(SERVER_BIN),
            "{list} ships the TD's server {SERVER_BIN}: the CVM image ships it alone"
        );
    }
}

/// On the shipped client side, a question reaches the TD through the relay
/// alone: the relay binary drives `relay`, whose modules read no
/// environment (above), and neither the lifecycle nor the catalog binary
/// carries a question or a completion. A failure means a shipped client
/// grew a second way to the TD.
#[test]
fn the_shipped_client_data_path_is_the_attested_relay() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let bins = workspace_bins(root);
    assert!(shipped("bin/proxy.rs").contains("relay::"));
    for module in ["relay.rs", "local_api.rs", "tls.rs", "remote_verify.rs"] {
        assert!(
            VERIFICATION_MODULES.contains(&module),
            "{module} left the sweep"
        );
    }
    let mut files = Vec::new();
    rust_files(
        &root.join("x0ne-engine-cloud").join("src"),
        root,
        &mut files,
    );
    let engine = bins["x0ne-engine"].0.clone();
    files.push((engine.clone(), shipped("bin/engine.rs")));
    for (name, body) in &files {
        for marker in [
            "chat/completions",
            "request.json",
            "answer.json",
            "\"messages\"",
        ] {
            assert!(
                !body.contains(marker),
                "{name} carries a question ({marker:?})"
            );
        }
    }
}

/// The TD binary drops dumpability and core files before it reads a key,
/// starts a thread or parses an argument.
#[test]
fn the_td_binary_hardens_itself_first() {
    let main = shipped("main.rs");
    let body = &main[main.find("\nfn main() {").expect("fn main")..];
    let body = &body[..body.find("\n}\n").unwrap()];
    let harden = body
        .find("x0ne_infer::harden::process()")
        .expect("main calls harden::process()");
    for later in ["take_env_key(", "Runtime::new(", "async_main("] {
        assert!(
            harden < body.find(later).unwrap_or_else(|| panic!("{later}")),
            "harden::process() must run before {later}"
        );
    }
}

/// The cloud TD sends a `/v1` stream's 200 a tick after the request
/// (`server::StreamHead::AtFirstTick`); the TD served directly, at the
/// generation's start. The simulated TDs of the tests are built as
/// `main.rs` says; this holds `main.rs` to it.
#[test]
fn the_cloud_td_sends_a_streams_head_a_tick_after_the_request() {
    let main = shipped("main.rs");
    let body = |start: &str| {
        let body = &main[main.find(start).unwrap_or_else(|| panic!("{start}"))..];
        body[..body.find("\n}\n").unwrap()].to_string()
    };
    assert!(body("\nasync fn run_cloud(")
        .contains("stream_head: x0ne_infer::server::StreamHead::AtFirstTick,"));
    assert!(body("\nasync fn run(")
        .contains("stream_head: x0ne_infer::server::StreamHead::AtFirstToken,"));
}

/// The cloud TD keeps no queue (`server::Admission::cloud_lanes`: one
/// answer per lane, none waiting, `server::Admission::cloud()` without a
/// batch), whatever `--max-queue` parses to: its lanes come from the cloud
/// config's batch alone. A batch this build cannot step exits 80 before
/// anything is collected (`core_backend::CoreEngine::linked`). The limits
/// of its two quote gates are `cloud_serve::GateLimits::for_lanes` of those
/// same lanes, the connections a relay opens to it at once and the callers
/// behind them, and of nothing else: no flag and no variable moves them.
/// `run_cloud` binds the engine once, to the config's batch, takes the
/// limits of both gates from it on one line, and `main.rs` names no quote
/// limits anywhere else: not one gate's (`QuoteLimits`), and so not
/// `QuoteLimits::default()`, the limits of a TD without lanes.
/// `cloud_serve.rs` gives each gate its own of the pair, and
/// `CloudState::new` refuses a pair past the ceiling before it builds
/// anything; the shipped file has no other way to a state (the tests' own,
/// for a bucket out of a test's way, is not compiled in).
/// The simulated TDs of the tests are built so; this holds `main.rs` to it.
#[test]
fn the_cloud_td_keeps_no_queue_and_sizes_its_quote_limits_on_its_lanes() {
    let main = shipped("main.rs");
    let start = "\nasync fn run_cloud(";
    let body = &main[main.find(start).unwrap_or_else(|| panic!("{start}"))..];
    let body = &body[..body.find("\n}\n").unwrap()];
    for line in [
        "let engine = x0ne_infer::core_backend::CoreEngine::of(loaded.config.batch.as_ref());",
        "engine.linked().map_err(|e| (80, e))?;",
        "admission: x0ne_infer::server::Admission::cloud_lanes(engine.lanes()),",
        "quote_limits: cloud_serve::GateLimits::for_lanes(engine.lanes()),",
    ] {
        assert!(body.contains(line), "run_cloud must say {line:?}");
    }
    assert!(
        !body.contains("QuoteLimits::default()"),
        "run_cloud must not take the quote limits of a TD without lanes"
    );
    assert_eq!(
        body.matches("let engine").count() + body.matches("let mut engine").count(),
        1,
        "run_cloud must bind the engine once, to the config's batch"
    );
    for named in ["GateLimits", "quote_limits"] {
        assert_eq!(
            main.matches(named).count(),
            1,
            "main.rs must name {named} once, where run_cloud takes them from the engine's lanes"
        );
    }
    assert_eq!(
        main.matches("QuoteLimits").count(),
        0,
        "main.rs must not name one gate's limits: both come from the pair run_cloud takes"
    );
    let serve = shipped("cloud_serve.rs");
    for line in [
        "quotes: QuoteGate::new(p.quote_limits.session),",
        "e2e_quotes: QuoteGate::new(p.quote_limits.key_documents),",
    ] {
        assert!(serve.contains(line), "cloud_serve.rs must say {line:?}");
    }
    assert_eq!(
        serve.matches("QuoteGate::new(").count(),
        2,
        "cloud_serve.rs must build its two gates and no other"
    );
    let start = "\n    pub fn new(p: CloudParts) -> Arc<Self> {\n";
    let new = &serve[serve.find(start).unwrap_or_else(|| panic!("{start}")) + start.len()..];
    let new = &new[..new.find("\n    }\n").unwrap()];
    let new = new.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        new.starts_with(
            "// SECURITY: the ceiling is held here, not in the limits' constructor alone. \
             if let Err(why) = p.quote_limits.within_the_ceiling() { panic!("
        ) && new.ends_with("} Self::build(p)"),
        "CloudState::new must refuse quote limits past the ceiling, then build: {new}"
    );
    assert_eq!(
        serve.matches("-> Arc<Self>").count(),
        2,
        "cloud_serve.rs must have one way to a state: new, and what it builds once it has checked"
    );
    assert_eq!(
        serve.matches("Self::build(p)").count(),
        1,
        "what builds a state must be called by new alone"
    );
    assert!(
        main.contains("\n80 CUDA not built in, or a batch this build cannot step,\n"),
        "--help must name both reasons for 80"
    );
}

/// SECURITY (denial of service): the quote bucket of a build that serves
/// refills on the clock and nothing else. A test drives the refill on a
/// time of its own (`QuoteGate::clock`): the field, its value and its
/// reading are `#[cfg(test)]`, which no build that serves compiles. A
/// failure is another time reaching the bucket outside `cfg(test)`: remove
/// it, or put it back under `cfg(test)`.
#[test]
fn the_quote_bucket_refills_on_the_clock_outside_cfg_test() {
    let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let serve = shipped("cloud_serve.rs");
    let start = serve
        .find("\npub struct QuoteGate {\n")
        .expect("pub struct QuoteGate");
    let fields = &serve[start..start + serve[start..].find("\n}\n").unwrap()];
    assert!(!fields.contains("clock:"), "{fields}");
    let gate = inherent_impl(&serve, "QuoteGate");
    assert!(!gate.contains("clock"), "{gate}");
    assert!(
        flat(&gate).contains(
            "let now = Instant::now(); let every = self.limits.refill_every.as_secs_f64();"
        ),
        "QuoteGate::take_token must read the clock: {gate}"
    );
}

/// The section `[name]` of a manifest, to the next header.
/// A test module in a file of its own (`tests.rs`, `*_tests.rs`, under
/// `tests/` or `*_tests/`, `fixtures.rs`): its parent declares it under
/// `#[cfg(test)]`, and no build that serves compiles it.
fn test_module(rel: &str) -> bool {
    rel.split('/').any(|part| {
        let stem = part.trim_end_matches(".rs");
        stem == "tests" || stem.ends_with("_tests") || stem == "fixtures"
    })
}

/// SECURITY (invariants 4 and 6): the cloud TD keys its
/// requests by the scope its config names, and by nothing else. `/v1`
/// takes `CloudConfig::v1_batch_client`: the relay's key, but each request
/// a key of its own under `sealed_caller` (`server.rs`,
/// `under_the_sealed_caller_scope_v1_is_alone_never_the_relay`). The sealed
/// route keys a request by the batch secret its body seals only when the
/// config names `sealed_caller` (`E2e::batching_by_secret` under
/// `CloudConfig::batches_by_secret`), and no other shipped code of
/// x0ne-infer turns a gateway to it. A failure is a TD that groups sealed
/// requests under another scope, or `/v1` beside them.
#[test]
fn the_cloud_td_batches_by_secret_under_the_sealed_caller_scope_alone() {
    let main = shipped("main.rs");
    let start = "\nasync fn run_cloud(";
    let body = &main[main.find(start).unwrap_or_else(|| panic!("{start}"))..];
    let body = &body[..body.find("\n}\n").unwrap()];
    let flat = |s: &str| s.split_whitespace().collect::<String>();
    let body = flat(body);
    for line in [
        "letbatch_client=loaded.config.v1_batch_client();",
        "batch_client,},",
        "ifloaded.config.batches_by_secret(){e2e.batching_by_secret().map_err(|e|(97,format!(\"e2egatewaybatchkey:{e}\")))?}else{e2e}",
    ] {
        assert!(body.contains(line), "run_cloud must say {line:?}");
    }
    assert!(
        !body.contains("batch_client:Some("),
        "/v1 keyed past the config"
    );
    let mut files = Vec::new();
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        "",
        &mut files,
    );
    files.sort();
    let calls: Vec<(String, usize)> = files
        .iter()
        .filter(|f| !test_module(f))
        .map(|f| {
            (
                f.clone(),
                shipped(f).matches(".batching_by_secret()").count(),
            )
        })
        .filter(|(_, n)| *n > 0)
        .collect();
    assert_eq!(
        calls,
        [("main.rs".to_string(), 1)],
        "who turns a gateway to it"
    );
}

/// SECURITY (stage 4b): the session batch a TD serves and its
/// recording twin of the tests step one engine. `core_backend.rs` builds
/// x0ne Core's session engine at one place (`session_engine`);
/// `load_session` hands it to `SessionBatchModel::over`, and
/// `load_session_recording` to `SessionBatchModel::over_recording` with the
/// history `StepKeys::from_env` opens. The twin is a `#[cfg(test)]` item:
/// the shipped code has no recorder. A failure is a GPU test that reads the
/// history of another engine than the served one, a twin that records
/// nothing, or a recorder in a build that serves.
#[test]
fn the_recording_twin_of_the_session_batch_steps_the_served_engine() {
    let flat = |s: &str| s.split_whitespace().collect::<String>();
    let (whole, served) = (src("core_backend.rs"), shipped("core_backend.rs"));
    // A function of the linked module, from its `fn` to its closing brace.
    let body_of = |source: &str, name: &str| -> String {
        let start = format!("fn {name}(");
        let from = source
            .find(&start)
            .unwrap_or_else(|| panic!("core_backend.rs: no {start}"));
        assert!(
            !source[from + 1..].contains(&start),
            "core_backend.rs: two {start}"
        );
        let rest = &source[from..];
        let end = rest
            .find("\n    }\n")
            .unwrap_or_else(|| panic!("core_backend.rs: {start} has no end"));
        flat(&rest[..end])
    };
    assert_eq!(
        whole.matches("SessionEngine::build(").count(),
        1,
        "the session engine is built at one place"
    );
    assert!(
        body_of(&served, "session_engine").contains("letengine=SessionEngine::build("),
        "session_engine builds the session engine"
    );
    let built = "let(engine,opened)=session_engine(artifacts,weights,device,shape)?;";
    let handed = "Box::new(CoreSessionStep::new(engine)),opened.tokenizer,opened.eos_ids,\
                  opened.digest_hex,device.into(),";
    let serves = body_of(&served, "load_session");
    for line in [built, &format!("SessionBatchModel::over({handed})")] {
        assert!(serves.contains(line), "load_session must say {line:?}");
    }
    for recorder in ["fn load_session_recording(", "over_recording(", "StepKeys"] {
        assert!(
            !served.contains(recorder),
            "the shipped core_backend.rs names {recorder:?}"
        );
    }
    let twin = body_of(&whole, "load_session_recording");
    for line in [
        built,
        "letkeys=crate::step_keys::StepKeys::from_env()?.ok_or_else(",
        &format!("SessionBatchModel::over_recording({handed}keys,)"),
    ] {
        assert!(
            twin.contains(line),
            "load_session_recording must say {line:?}"
        );
    }
    assert!(
        !twin.contains("SessionBatchModel::over("),
        "the twin builds a model that records nothing"
    );
    assert!(
        flat(&whole).contains("#[cfg(test)]pub(crate)fnload_session_recording("),
        "the twin is an item of the tests alone"
    );
}

/// SECURITY: both sealed paths read an opened
/// body through `E2e::read_opened` alone, which takes `x0ne.batch_secret`
/// out of it, wiped, before anything can refuse it, whatever the gateway
/// batches by; no other line of `e2e_gateway.rs` reads an opened body into
/// a `Value`. A failure is a path that holds a secret in a `Value` a
/// refusal can drop.
#[test]
fn the_sealed_paths_read_an_opened_body_through_read_opened_alone() {
    let gateway = shipped("e2e_gateway.rs");
    let flat: String = gateway.split_whitespace().collect();
    assert_eq!(
        flat.matches("e2e.read_opened(opened)").count(),
        2,
        "answer and answer_stream"
    );
    assert_eq!(
        flat.matches("serde_json::from_slice::<serde_json::Value>(&opened.body)")
            .count(),
        1,
        "read_opened alone"
    );
    // The first characters of each function, flattened, cut on a character.
    let head = |from: &str, n: usize| -> String { from.chars().take(n).collect() };
    let read = head(
        &flat[flat.find("pubfnread_opened(").expect("read_opened")..],
        600,
    );
    assert!(
        read.contains("drop(opened);letkey=self.batch_key(&mutbody);"),
        "{read}"
    );
    let key = head(&flat[flat.find("fnbatch_key(").expect("batch_key")..], 400);
    assert!(
        key.contains("None=>{crate::batch_secret::scrub(body);None}"),
        "{key}"
    );
}

/// SECURITY (stage 4a): a session config names a batch only
/// when its relay is asked for one (`--session-batch`,
/// `relay::Args::session_batch`), and no served caller of the relay in this
/// tree asks: the lifecycle (x0ne-engine-cloud) names no batch and passes no
/// such flag. A session config is written by the relay alone (`relay.rs`,
/// `CloudConfig::new`), whose bytes the TD's quote must bind, byte for byte
/// (`remote_verify.rs`). The relay writes a batch at one place, under that
/// flag, and only of the scope `sealed_caller`; the flag's value is read
/// into a shape at one place (`SessionBatch::from_flag`), its default none;
/// no other shipped code of x0ne-infer calls `with_batch`, builds a session
/// batch's shape or writes the scope; the flag as an argument, quoted
/// whole, is in the relay's binary alone, where it is read, and its name in
/// any other form in that binary, its parser's error text and the relay's
/// documentation only. A failure is a served writer of a batch no flag
/// asked for, the blind batch's scope written by the relay, or the
/// lifecycle, or any shipped code, handing the flag to a relay.
#[test]
fn a_session_config_names_a_batch_only_when_its_relay_is_asked_for_one() {
    let flat = |text: &str| -> String { text.chars().filter(|c| !c.is_whitespace()).collect() };
    let relay = shipped("relay.rs");
    assert_eq!(relay.matches(".with_batch(").count(), 1, "relay.rs");
    assert!(
        flat(&relay).contains(
            "ifletSome(shape)=args.session_batch{config=config.with_batch(ScopedBatch::SealedCaller(shape));}"
        ),
        "the relay writes a batch only under its flag, of the scope sealed_caller"
    );
    assert!(!relay.contains("ScopedBatch::Client"), "relay.rs");
    assert!(!relay.contains("\"sealed_caller\""), "relay.rs");
    assert!(relay.contains("let mut config = CloudConfig::new("));
    let proxy = shipped("bin/proxy.rs");
    assert!(!proxy.contains(".with_batch("), "bin/proxy.rs");
    assert!(
        proxy.contains("let mut session_batch = None;"),
        "bin/proxy.rs"
    );
    assert!(
        flat(&proxy).contains(
            "\"--session-batch\"=>{session_batch=Some(x0ne_infer::cloud_config::SessionBatch::from_flag(&value(\"--session-batch\",)?)?)}"
        ),
        "bin/proxy.rs reads --session-batch through SessionBatch::from_flag"
    );
    assert!(shipped("remote_verify.rs")
        .contains("if doc.binding.config_sha256_hex != hex(&config.sha256) {"));
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir.parent().unwrap();
    let mut shipped_files = Vec::new();
    rust_files(&crate_dir.join("src"), root, &mut shipped_files);
    rust_files(
        &root.join("x0ne-engine-cloud/src"),
        root,
        &mut shipped_files,
    );
    assert!(shipped_files.len() > 100, "{}", shipped_files.len());
    let mut seen = Vec::new();
    let mut flagged = Vec::new();
    let mut quoted = Vec::new();
    for (rel, text) in shipped_files.iter().filter(|(rel, _)| !test_module(rel)) {
        let text = if rel.starts_with("x0ne-infer/src/") {
            shipped(rel.trim_start_matches("x0ne-infer/src/"))
        } else {
            text.clone()
        };
        let calls = text.matches(".with_batch(").count();
        let built = text.matches("SessionBatch {").count()
            - text.matches("struct SessionBatch {").count()
            - text.matches("impl SessionBatch {").count();
        let written = text.matches("\"sealed_caller\"").count();
        if calls + built + written > 0 {
            seen.push((rel.clone(), calls, built, written));
        }
        if text.contains("session-batch") || text.contains("session_batch") {
            flagged.push(rel.clone());
        }
        let as_an_argument = text.matches("\"--session-batch\"").count();
        if as_an_argument > 0 {
            quoted.push((rel.clone(), as_an_argument));
        }
    }
    // The flag as an argument, quoted whole, is in the relay's binary alone:
    // the arm that reads it and the name it gives its value. No shipped code
    // hands it to a relay.
    assert_eq!(quoted, [("x0ne-infer/src/bin/proxy.rs".to_string(), 2)]);
    assert_eq!(
        seen,
        [
            ("x0ne-infer/src/cloud_config.rs".to_string(), 0, 1, 0),
            ("x0ne-infer/src/relay.rs".to_string(), 1, 0, 0),
        ]
    );
    let from_flag = shipped("cloud_config.rs");
    let from_flag = &from_flag[from_flag.find("pub fn from_flag(").expect("from_flag")..];
    assert!(
        from_flag[..from_flag.find("\n    }\n").unwrap()].contains("SessionBatch {"),
        "the one shape cloud_config.rs builds is the flag's"
    );
    assert!(
        flagged.iter().all(|rel| rel.starts_with("x0ne-infer/src/")),
        "the lifecycle names a session batch: {flagged:?}"
    );
    // The flag's name in any other form: its reader, its parser's error
    // text (`SessionBatch::from_flag`) and the relay's own documentation.
    for rel in &flagged {
        let text = shipped(rel.trim_start_matches("x0ne-infer/src/"));
        if text.contains("session-batch") {
            assert!(
                [
                    "x0ne-infer/src/bin/proxy.rs",
                    "x0ne-infer/src/cloud_config.rs",
                    "x0ne-infer/src/relay.rs",
                ]
                .contains(&rel.as_str()),
                "{rel} names the relay's flag"
            );
        }
    }
}

/// SECURITY: the scope `across_callers` is written at one place, by the relay
/// under `--across-callers`, off by default; the flag is read in the relay's
/// binary alone, and the lifecycle never passes it. The engine that serves
/// it is built at one place, for a config that names it. Each line of shipped
/// code that names the scope, or a function that sets it, is listed here,
/// however it is written. A failure is another way for different callers'
/// requests to share a step.
#[test]
fn the_scope_across_callers_is_written_under_its_own_flag_alone() {
    let flat = |text: &str| -> String { text.chars().filter(|c| !c.is_whitespace()).collect() };
    assert!(flat(&shipped("relay.rs"))
        .contains("ifargs.across_callers{config=config.batching_across_callers()"));
    let proxy = shipped("bin/proxy.rs");
    assert!(proxy.contains("let mut across_callers = false;"));
    assert!(proxy.contains("\"--across-callers\" => across_callers = true,"));
    assert!(shipped("main.rs")
        .contains("batch => open_batch(artifacts, &device, batch.timed(&loaded.config))?,"));
    assert!(flat(&shipped("core_backend.rs")).contains(
        "Box::new(load_session(&self.artifacts,weights,&self.device,shape)?.across_callers(turn)?,)"
    ));
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = crate_dir.parent().unwrap();
    let mut files = Vec::new();
    rust_files(&crate_dir.join("src"), root, &mut files);
    rust_files(&root.join("x0ne-engine-cloud/src"), root, &mut files);
    let (mut named, mut flagged) = (Vec::new(), Vec::new());
    for (rel, text) in files.iter().filter(|(rel, _)| !test_module(rel)) {
        let of = rel.strip_prefix("x0ne-infer/src/").unwrap_or(rel);
        let lines = names_across_callers(text);
        named.extend(lines.into_iter().map(|line| (of, line)));
        // The scope as a config or a flag writes it, in a string.
        let quoted = text.matches("\"--across-callers\"").count();
        let written = text.replace('\\', "").matches("\"across_callers\"").count();
        if quoted + written > 0 {
            flagged.push((of, quoted, written));
        }
    }
    assert_eq!(flagged, [("bin/proxy.rs", 1, 0)]);
    named.sort();
    let listed = [
        // Read, and written once.
        (
            "cloud_config.rs",
            "Some(ScopedBatch::SealedCaller(_) | ScopedBatch::AcrossCallers(_))",
        ),
        (
            "cloud_config.rs",
            "let Some(ScopedBatch::AcrossCallers(s)) = self.batch else {",
        ),
        (
            "cloud_config.rs",
            "pub fn batching_across_callers(mut self) -> Result<Self, String> {",
        ),
        (
            "cloud_config.rs",
            "self.batch = Some(ScopedBatch::AcrossCallers(shape));",
        ),
        // The types a config is read into.
        ("cloud_config_types.rs", "AcrossCallers(SessionBatch),"),
        ("cloud_config_types.rs", "AcrossCallers,"),
        (
            "cloud_config_types.rs",
            "Self::AcrossCallers(_) => BatchScope::AcrossCallers,",
        ),
        (
            "cloud_config_types.rs",
            "Self::AcrossCallers(s) if s.lanes < 4 => Err(format!(",
        ),
        (
            "cloud_config_types.rs",
            "Self::SealedCaller(s) | Self::AcrossCallers(s) => s.check(),",
        ),
        // The engine, for a config that names the scope.
        ("core_backend.rs", ".across_callers(turn)?,"),
        (
            "core_backend.rs",
            "Some(crate::cloud_config::ScopedBatch::AcrossCallers(s)) => {",
        ),
        ("relay.rs", ".batching_across_callers()"),
        // The step thread is told, by the model alone.
        (
            "session_batch.rs",
            ".send(In::AcrossCallers(Across { turn, late }))",
        ),
        ("session_batch.rs", "AcrossCallers(Across),"),
        (
            "session_batch.rs",
            "In::AcrossCallers(across) => self.across = Some(across),",
        ),
        (
            "session_batch.rs",
            "pub fn across_callers(mut self, turn: TurnTime) -> anyhow::Result<Self> {",
        ),
    ];
    let named: Vec<_> = named
        .iter()
        .map(|(of, line)| (*of, line.as_str()))
        .collect();
    assert_eq!(named, listed);
}

/// The lines of `text`, comments and strings left out, that name the scope
/// `across_callers` as a value (`AcrossCallers`, whatever its path) or a
/// function that sets it.
fn names_across_callers(text: &str) -> Vec<String> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let names = |line: &str| {
        ["AcrossCallers", "batching_across_callers", "across_callers"]
            .iter()
            .any(|name| {
                line.match_indices(name).any(|(at, _)| {
                    let (before, after) = (&line[..at], &line[at + name.len()..]);
                    // `across_callers` alone is a flag's field too: its calls
                    // and its paths are the function's.
                    let whole = !before.ends_with(word) && !after.starts_with(word);
                    whole
                        && (*name != "across_callers"
                            || after.trim_start().starts_with('(')
                            || before.ends_with("::"))
                })
            })
    };
    let code = code_only(text);
    let lines = code.lines().filter(|line| names(line));
    lines.map(|line| line.trim().to_string()).collect()
}

/// [`names_across_callers`] knows the scope however a source writes it, and
/// takes a comment, a string, a flag's field or a longer name for nothing.
#[test]
fn the_scope_across_callers_is_known_in_every_writing() {
    for line in [
        "self.batch = Some(ScopedBatch::AcrossCallers(shape));",
        "config.with_batch(ScopedBatch::AcrossCallers(s))",
        "let batch = crate::cloud_config::ScopedBatch::AcrossCallers(shape).into();",
        "let scope: fn(SessionBatch) -> ScopedBatch = ScopedBatch::AcrossCallers;",
        "use crate::cloud_config::ScopedBatch::{AcrossCallers as Shared, Client};",
        "AcrossCallers(s)",
        "config.batching_across_callers()",
        "let config = CloudConfig::batching_across_callers(config)?;",
        "model.across_callers(turn)?",
        "let shared = SessionBatchModel::across_callers;",
    ] {
        assert_eq!(names_across_callers(line), [line]);
    }
    for line in [
        "/// [`SessionBatchModel::across_callers`]",
        "return Err(\"ScopedBatch::AcrossCallers(s)\".into());",
        "if args.across_callers {",
        "models: &'static [AcrossCallersModel],",
        "key.batches_across_callers()",
    ] {
        assert!(names_across_callers(line).is_empty(), "{line}");
    }
}

fn manifest_section(manifest: &str, name: &str) -> String {
    let start = manifest
        .find(&format!("\n[{name}]\n"))
        .unwrap_or_else(|| panic!("Cargo.toml has no [{name}]"));
    let rest = &manifest[start + name.len() + 3..];
    rest[..rest.find("\n[").unwrap_or(rest.len())].to_string()
}

/// The archive key is pinned in the source: one constructor, no flag, no
/// variable. Only a debug build with `test-archive-key` (a self
/// dev-dependency) pins the TEST key; a default or a release build pins
/// `RELEASE`. The reference is verified before it is parsed, and only
/// `load` builds one.
#[test]
fn the_archive_key_is_pinned_and_the_test_key_never_ships() {
    let key = shipped("archive_key.rs");
    let production = &key[key.find("pub fn production()").expect("production()")..];
    let production = &production[..production.find("\n    }\n").expect("end of production()")];
    let cfgs: Vec<&str> = production
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("#[cfg"))
        .collect();
    assert_eq!(
        cfgs,
        [
            "#[cfg(all(feature = \"test-archive-key\", debug_assertions))]",
            "#[cfg(not(all(feature = \"test-archive-key\", debug_assertions)))]",
        ],
        "production() picks the TEST key in debug builds with the feature only"
    );
    let test_branch = &production[production.find(cfgs[0]).unwrap()..];
    let test_branch = &test_branch[..test_branch.find(cfgs[1]).unwrap()];
    assert!(test_branch.contains("test_key::keyring()"), "{test_branch}");
    // The floor of the images a key admits goes with the key: the TEST
    // floor with the TEST key alone, the release floor in every other build.
    assert!(
        test_branch.contains("test_key::MIN_IMAGE_VERSION"),
        "{test_branch}"
    );
    let release_branch = &production[production.find(cfgs[1]).unwrap()..];
    assert!(
        release_branch.contains("crate::reference::MIN_IMAGE_VERSION")
            && !release_branch.contains("test_key"),
        "{release_branch}"
    );
    assert!(
        !key.contains("compile_error!"),
        "a compile_error! on the feature breaks `cargo test --release` (2026-10-17)"
    );
    // `min_image_version` reads the floor the constructor set; it builds
    // nothing.
    assert_eq!(
        fn_names(&inherent_impl(&key, "Anchor")),
        ["production", "key", "verify", "min_image_version"],
        "impl Anchor grew a constructor"
    );
    assert!(key.contains("pub const RELEASE: Option<Pin>"));

    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")).unwrap();
    let features = manifest_section(&manifest, "features");
    assert!(features.contains("test-archive-key = []"), "{features}");
    assert!(
        !features
            .lines()
            .any(|l| l.trim_start().starts_with("default")),
        "a default feature list: {features}"
    );
    let implied: Vec<&str> = features
        .lines()
        .filter(|l| !l.trim_start().starts_with('#') && l.contains("\"test-archive-key\""))
        .collect();
    assert!(
        implied.is_empty(),
        "a feature implies the TEST key: {implied:?}"
    );
    let me = manifest_section(&manifest, "dev-dependencies")
        .lines()
        .find(|l| l.trim_start().starts_with("x0ne-infer"))
        .expect("the crate is its own dev-dependency")
        .to_string();
    assert!(
        me.contains("path = \".\"")
            && me.contains("features = [\"test-archive-key\", \"candle-reference\"]"),
        "{me}"
    );
    assert!(
        !manifest_section(&manifest, "dependencies").contains("test-archive-key"),
        "[dependencies] enables the TEST key"
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    // Every script the deb step of ci/ci.sh runs (`/ci/inside-deb*.sh` outside
    // a comment): a second one, as the lab's was until 2026-11-04, joins by its call.
    let ci = std::fs::read_to_string(root.join("ci/ci.sh")).unwrap();
    let mut debs: Vec<String> = ci
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .flat_map(str::split_whitespace)
        .filter_map(|w| w.strip_prefix("/ci/"))
        .filter(|n| n.starts_with("inside-deb"))
        .map(|n| format!("ci/{n}"))
        .collect();
    debs.dedup();
    assert!(debs.iter().any(|d| d == "ci/inside-deb.sh"), "{debs:?}");
    for release in debs.iter().map(String::as_str).chain([
        ".github/workflows/release.yml",
        "x0ne-engine-cloud/Cargo.toml",
    ]) {
        let body = std::fs::read_to_string(root.join(release)).unwrap();
        assert!(
            !body.contains("test-archive-key") && !body.contains("--all-features"),
            "{release} can build with the TEST archive key"
        );
    }
    // The release test build is where the TEST key must NOT be pinned
    // (tests/cloud_proxy_bin.rs): make ci runs it, the probe example with it.
    let inside = std::fs::read_to_string(root.join("ci/inside.sh")).unwrap();
    let steps = inside
        .lines()
        .find(|l| l.starts_with("STEPS="))
        .expect("ci/inside.sh STEPS");
    assert!(
        steps.split([' ', '}']).any(|w| w == "test-release"),
        "make ci does not run test-release: {steps}"
    );
    let step = inside
        .lines()
        .find(|l| l.trim_start().starts_with("test-release)"))
        .expect("ci/inside.sh has a test-release step");
    for want in [
        "cargo test",
        "--release",
        "-p x0ne-infer",
        "--all-targets",
        "--features probe",
    ] {
        assert!(step.contains(want), "test-release lacks {want}: {step}");
    }

    let proxy = shipped("bin/proxy.rs");
    assert!(proxy.contains("archive_key::Anchor::production()"));
    // The pin comes before the reference is looked for: a build made before
    // the signing ceremony answers 99 even with no reference installed.
    // Whitespace dropped: rustfmt splits method chains over lines.
    let main: String = proxy[proxy.find("fn main()").expect("proxy main")..]
        .split_whitespace()
        .collect();
    let pin = main
        .find("archive_key.key()")
        .expect("proxy main checks the pin");
    let default = main
        .find("default_path()")
        .expect("proxy main finds the installed reference");
    assert!(
        pin < default,
        "proxy main looks for the reference before it checks the pin"
    );
    for (i, _) in proxy.match_indices("Anchor::") {
        assert!(
            proxy[i..].starts_with("Anchor::production()"),
            "proxy.rs reaches the archive key other than by production()"
        );
    }
    assert!(proxy.contains("transparency::Anchor::production()"));
    let log_pin = main
        .find("tlog.policy()")
        .expect("proxy main checks the transparency log pin");
    assert!(
        log_pin < default,
        "proxy main looks for the reference before it checks the log pin"
    );

    let reference = shipped("reference.rs");
    let signed = &reference[reference
        .find("pub(crate) fn load_signed(")
        .expect("load_signed")..];
    let signed = &signed[..signed.find("\n}\n").unwrap()];
    // load_signed hands the bytes it read to admit_signed, the one body that
    // admits a reference (x0ne-sdk's admit_offline runs it too), with the
    // log check of the file it read.
    assert!(
        signed.contains("admit_signed(&bytes, &sig, key, log, now_unix,"),
        "load_signed does not admit the bytes it read through admit_signed"
    );
    assert!(
        signed.contains("transparency::check_file(path, &bytes, log,"),
        "load checks the transparency log"
    );
    let admit = &reference[reference
        .find("pub(crate) fn admit_signed(")
        .expect("admit_signed")..];
    let admit = &admit[..admit.find("\n}\n").unwrap()];
    let pinned = admit
        .find("key.key()")
        .expect("admit_signed checks the key pin");
    let verified = admit
        .find(".verify(bytes, signature, now_unix)")
        .expect("admit_signed verifies the bytes");
    // The transparency log, after the signature; nothing parses before both.
    let logged = admit
        .find("logged(policy)")
        .expect("admit_signed checks the transparency log");
    assert!(
        pinned < verified && verified < logged,
        "admit_signed must check the pins, the signature, then the log"
    );
    assert!(!signed.contains("parse("), "load_signed parses");
    assert!(!admit.contains("parse("), "admit_signed parses");
    let offline = &reference[reference
        .find("pub fn admit_offline(")
        .expect("admit_offline")..];
    let offline = &offline[..offline.find("\n}\n").unwrap()];
    let admitted = offline
        .find("admit_signed(bytes, signature, key, log, now_unix,")
        .expect("admit_offline admits through admit_signed");
    let parsed = offline.find("parse(bytes)").expect("admit_offline parses");
    assert!(admitted < parsed, "admit_offline parses before admitting");
    // Every loader admits the bytes through load_signed and parses them only
    // in its schema's from_signed, which takes what load_signed built.
    let snp_reference = shipped("snp_reference.rs");
    let remote_verify = shipped("remote_verify.rs");
    for (file, body, start) in [
        ("reference.rs", &reference, "pub fn load("),
        ("snp_reference.rs", &snp_reference, "pub fn load("),
        ("remote_verify.rs", &remote_verify, "    pub fn load("),
    ] {
        let load = &body[body.find(start).unwrap_or_else(|| panic!("{file}: load"))..];
        let load = &load[..load.find("\n}\n").unwrap()];
        assert!(
            load.contains("load_signed(path, explicit, key, log, state_dir, now_unix, how)?"),
            "{file}: load does not go through load_signed"
        );
        assert!(
            load.contains("from_signed("),
            "{file}: load skips from_signed"
        );
        assert!(
            !load.contains("parse("),
            "{file}: load parses outside from_signed"
        );
        assert!(
            !load.contains("fs::read"),
            "{file}: load reads the file itself"
        );
    }
    for (file, body) in [
        ("reference.rs", &reference),
        ("snp_reference.rs", &snp_reference),
    ] {
        let from = &body[body
            .find("pub(crate) fn from_signed(")
            .unwrap_or_else(|| panic!("{file}: from_signed"))..];
        let from = &from[..from.find("\n}\n").unwrap()];
        assert!(
            from.contains("SignedBytes,"),
            "{file}: from_signed takes other bytes"
        );
        assert!(
            from.contains("parse(&s.bytes)"),
            "{file}: from_signed parses other bytes"
        );
        assert_eq!(
            literals(body, "Loaded"),
            1,
            "{file}: one Loaded literal, in from_signed()"
        );
    }
    assert_eq!(
        literals(&reference, "SignedBytes"),
        1,
        "one SignedBytes literal, in load_signed()"
    );
    for name in VERIFICATION_MODULES
        .iter()
        .filter(|n| **n != "reference.rs")
    {
        assert_eq!(
            literals(&shipped(name), "SignedBytes"),
            0,
            "{name} builds SignedBytes"
        );
    }
    for name in VERIFICATION_MODULES
        .iter()
        .chain(&["bin/proxy.rs", "main.rs"])
    {
        assert!(
            !shipped(name).contains("reference::Loaded {"),
            "{name} builds a reference without its signature"
        );
    }
}

/// One recipe for what ships and what `make ci` tests, so the tests run the bytes shipped (2026-10-25):
/// `Cargo.toml` defines one profile, `release`, with the line tables `ci/strip-release.sh`
/// moves out, and beside it only the opt-level of dependencies in dev and test builds
/// (`[profile.dev.package."*"]`, 2026-10-30), which no shipped binary uses; every build of a
/// shipped binary and the step `test-release` use `--release`, never `--profile`; each
/// delivery script refuses `CARGO_PROFILE_*` and `RUSTFLAGS` before its first cargo command
/// (`ci/release-env.sh`); `make ci` (step `release-refusal`) runs `x0ne-infer` through
/// `ci/release-refusal.sh`. No .deb and no release archive ships `x0ne-infer` since
/// 2026-11-04: the CVM image does. A failure means a shipped binary may again be built by a
/// recipe no test runs.
#[test]
fn the_shipped_binaries_and_test_release_share_one_profile() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |rel: &str| {
        std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
    };
    let code = |text: &str| -> Vec<String> {
        text.lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .map(str::to_string)
            .collect()
    };

    let cargo = read("Cargo.toml");
    let profiles: Vec<&str> = cargo
        .lines()
        .filter(|l| l.trim_start().starts_with("[profile."))
        .collect();
    assert_eq!(
        profiles,
        ["[profile.dev.package.\"*\"]", "[profile.release]"],
        "Cargo.toml profiles"
    );
    let table = |header: &str| -> String {
        let t = &cargo[cargo.find(header).unwrap()..];
        t[..t[1..].find("\n[").map_or(t.len(), |i| i + 1)].to_string()
    };
    let deps = table("[profile.dev.package.\"*\"]");
    let keys: Vec<String> = code(&deps)
        .iter()
        .skip(1)
        .filter_map(|l| l.split_once('=').map(|(k, _)| k.trim().to_string()))
        .collect();
    assert_eq!(keys, ["opt-level"], "{deps}");
    let release = table("[profile.release]");
    assert!(
        release.contains("debug = \"line-tables-only\"") && release.contains("strip = \"none\""),
        "{release}"
    );

    for script in ["ci/inside-deb.sh", "scripts/sbom.sh"] {
        let lines = code(&read(script));
        let builds: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("cargo build") || l.contains("cargo auditable build"))
            .collect();
        assert!(!builds.is_empty(), "{script} builds nothing");
        for b in builds {
            assert!(
                b.contains("--release") && !b.contains("--profile"),
                "{script}: {b}"
            );
        }
        let guard = lines
            .iter()
            .position(|l| l.contains("release-env.sh"))
            .unwrap_or_else(|| panic!("{script} does not run ci/release-env.sh"));
        let first_cargo = lines
            .iter()
            .position(|l| l.contains("cargo "))
            .unwrap_or_else(|| panic!("{script}: no cargo"));
        assert!(guard < first_cargo, "{script} runs cargo before the guard");
    }

    let inside = read("ci/inside.sh");
    let step = inside
        .lines()
        .find(|l| l.trim_start().starts_with("test-release)"))
        .expect("ci/inside.sh has a test-release step");
    assert!(
        step.contains("--release") && !step.contains("--profile"),
        "{step}"
    );
    for list in ["STEPS=", "LANE_C="] {
        let line = inside
            .lines()
            .find(|l| l.starts_with(list))
            .unwrap_or_else(|| panic!("ci/inside.sh: {list}"));
        assert!(
            line.split_whitespace()
                .any(|s| s.trim_matches('"') == "release-refusal"),
            "{list} lacks release-refusal"
        );
    }
    let refusal = &inside[inside
        .find("release_refusal() {")
        .expect("ci/inside.sh defines release_refusal")..];
    let refusal = &refusal[..refusal.find("\n}").unwrap()];
    assert!(
        refusal.contains("cargo build --release")
            && !refusal.contains("--profile")
            && !refusal.contains("--features")
            && refusal.contains("bash /src/ci/release-refusal.sh"),
        "{refusal}"
    );
}

/// `source` without its comments, strings and char literals.
fn code_only(source: &str) -> String {
    let code = code_mask(source);
    let kept: Vec<u8> = source
        .bytes()
        .zip(code)
        .filter_map(|(b, is_code)| is_code.then_some(b))
        .collect();
    String::from_utf8_lossy(&kept).into_owned()
}

/// SECURITY (time padding): a stream, and a refusal whose request says it is
/// a stream, leave on sizes of one tick, `stream::TICK`, one second at least
/// (`padding::MIN_TICKS`); of those the host reads no shorter time. A whole
/// answer's time is not padded: it leaves when it is built, its error when
/// it is decided. The unit tests of the crate that assert no time serve at
/// a shorter tick (`padding::Tick::SHORT`) so that they do not wait a second
/// a request. In shipped code `padding::Tick` has no field and one value,
/// its period is the constant, and what waits reads it: no flag, variable or
/// configuration field reaches it. (The cadence of a sealed stream is the
/// session's, from its signed config: `e2e_stream`, another matter.)
///
/// A failure means a tick other than the constant is reachable outside
/// `cfg(test)`: remove it, or put it back under `cfg(test)`.
#[test]
fn the_padding_tick_is_the_constant_outside_cfg_test() {
    let flat = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let block = |body: &str, head: &str| {
        let start = body.find(head).unwrap_or_else(|| panic!("no `{head}`"));
        let rest = &body[start..];
        rest[..rest.find("\n}\n").expect("closing brace")].to_string()
    };
    let stream = shipped("stream.rs");
    let padding = shipped("padding.rs");
    assert!(
        stream.contains("\npub const TICK: Duration = Duration::from_millis(100);\n"),
        "stream::TICK is no longer 100 ms"
    );
    assert!(
        padding.contains("\npub const MIN_TICKS: u64 = 10;\n"),
        "padding::MIN_TICKS is no longer 10"
    );

    // The type: no field, one literal, a period that is the constant.
    assert!(
        flat(&padding).contains("pub struct Tick { }"),
        "padding::Tick has a field outside cfg(test)"
    );
    let tick = inherent_impl(&padding, "Tick");
    assert_eq!(tick.matches("fn ").count(), 2, "period and floor: {tick}");
    assert_eq!(self_literals(&tick), 1, "{tick}");
    assert!(
        flat(&tick).contains("pub const PRODUCTION: Self = Self { };"),
        "{tick}"
    );
    assert!(
        flat(&tick).contains("pub const fn period(self) -> Duration { crate::stream::TICK }"),
        "{tick}"
    );
    assert!(
        flat(&tick).contains("self.period() .saturating_mul("),
        "{tick}"
    );
    assert!(!tick.contains("Duration::from"), "{tick}");

    // What holds a tick hands out production's.
    let server = shipped("server.rs");
    assert!(
        !block(&server, "pub struct Serving {").contains("tick:"),
        "server::Serving carries a tick outside cfg(test)"
    );
    // Its accessor went with its last reader outside cfg(test).
    assert!(
        !inherent_impl(&server, "Serving").contains("fn tick"),
        "server::Serving::tick is back: it hands out production's, or this fails"
    );
    assert!(
        flat(&block(&padding, "impl Default for Turns {")).contains("tick: Tick::PRODUCTION,"),
        "padding::Turns::default"
    );
    assert!(
        flat(&stream).contains(
            "pub fn ticking(tick: crate::padding::Tick) -> Self { \
             Self::every(Instant::now(), tick.period()) }"
        ),
        "stream::Clock::ticking"
    );

    // What waits reads the tick, and nothing else gives it a period: a
    // stream's refusal before the model waits for a `Leaves`, which
    // padding.rs alone builds, its one field private: the lease's floor
    // after the edge the turn began on or would have, or the end of the
    // turn the request was read in. No stream's refusal leaves before the
    // floor; a whole answer's waits for none.
    for (file, f, wait) in [
        (
            "server.rs",
            "whole_refused",
            "leaves: crate::padding::Leaves,",
        ),
        ("server.rs", "whole_refused", "sleep_until(leaves.at())"),
        (
            "e2e_gateway.rs",
            "refused",
            "(leaves: crate::padding::Leaves)",
        ),
        ("e2e_gateway.rs", "refused", "sleep_until(leaves.at())"),
        (
            "serving_lease.rs",
            "refusal_at",
            "Leaves::floor_after(self.turns.next_edge(asked), self.tick())",
        ),
    ] {
        let body = shipped(file);
        let start = body
            .find(&format!("fn {f}("))
            .unwrap_or_else(|| panic!("{file}: no fn {f}"));
        let end = start + body[start..].find("\n}\n").expect("closing brace");
        assert!(body[start..end].contains(wait), "{file} {f}: {wait}");
    }
    assert!(
        padding.contains("\npub struct Leaves(tokio::time::Instant);\n"),
        "padding::Leaves: one private field"
    );
    let leaves = inherent_impl(&padding, "Leaves");
    assert_eq!(leaves.matches("Self(").count(), 1, "{leaves}");
    assert!(
        flat(&leaves).contains(
            "pub fn floor_after(edge: tokio::time::Instant, tick: Tick) -> Self { \
             Self(edge + tick.floor()) }"
        ),
        "{leaves}"
    );
    assert_eq!(
        padding.matches("Leaves(").count(),
        2,
        "padding::Leaves built outside floor_after and Turn::leaves"
    );
    assert!(
        flat(&padding).contains("pub fn leaves(&mut self) -> Leaves { Leaves(self.ends()) }"),
        "padding::Turn::leaves"
    );
    let lib = shipped("lib.rs");
    let mut files = Vec::new();
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        "",
        &mut files,
    );
    files.sort();
    let (mut swept, mut releases, mut clocks) = (0, 0, Vec::new());
    for file in &files {
        // A module `lib.rs` declares under `cfg(test)` is no shipped code.
        let module = file.strip_suffix(".rs").unwrap_or(file);
        let declared = module.contains('/')
            || ["lib", "main"].contains(&module)
            || lib.contains(&format!("mod {module};"));
        if !declared {
            continue;
        }
        swept += 1;
        let body = code_only(&shipped(file));
        for test_only in ["Tick::SHORT", ".ticking(", "Turns::every("] {
            assert!(!body.contains(test_only), "{file}: {test_only} is shipped");
        }
        if file != "padding.rs" {
            // `Tick {` after a path is a literal, unless a signature returns it.
            for (at, _) in body.match_indices("Tick {") {
                let path = body[..at]
                    .trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == ':');
                assert!(
                    ["-> ", "struct ", "impl ", "for "]
                        .iter()
                        .any(|before| path.ends_with(before)),
                    "{file} builds a Tick"
                );
            }
            assert!(!body.contains("MIN_TICKS") || file == "stream.rs", "{file}");
        }
        if !["padding.rs", "stream.rs"].contains(&file.as_str()) {
            assert!(
                !body.contains("stream::TICK"),
                "{file} reads stream::TICK and not a padding::Tick"
            );
        }
        for (at, _) in body.match_indices("release_after(") {
            if body[..at].ends_with("fn ") {
                continue;
            }
            let call = &body[at..at + body[at..].find(';').expect("a statement")];
            assert!(call.contains(".period())"), "{file}: {call}");
            releases += 1;
        }
        if body.contains("Clock::every(") {
            clocks.push(file.as_str());
        }
    }
    assert!(swept > 60, "{swept} shipped sources swept");
    assert_eq!(releases, 2, "release_after: a turn, a stream");
    // The sealed stream's, at its session's cadence.
    assert_eq!(clocks, ["e2e_gateway.rs"]);
    for file in ["padding.rs", "stream.rs", "serving_lease.rs"] {
        let body = code_only(&shipped(file));
        for read in ["env::", "var(", "var_os("] {
            assert!(!body.contains(read), "{file} reads {read}");
        }
    }
}

/// The public functions of the crate's shipped code in the shape of a server's
/// entry, `(file, name, withholds)`: at any depth, `async` or not, a signature
/// that names a router, a listener or the rest of a middleware, or gives a
/// response back. `withholds`: its first statement is the call of
/// `server::withhold_at_entry`. Comments, strings and test items are out.
fn server_entries(files: &[(String, String)]) -> Vec<(String, String, bool)> {
    const SHAPES: [&str; 5] = [
        "Router",
        "TcpListener",
        "UnixListener",
        "middleware::Next",
        "-> Response",
    ];
    let mut found = Vec::new();
    for (file, text) in files {
        let code = code_only(text);
        for (at, _) in code.match_indices("pub ") {
            let item = &code[at + 4..];
            let item = item.strip_prefix("async ").unwrap_or(item);
            let Some(item) = item.strip_prefix("fn ") else {
                continue;
            };
            let open = item.find("{\n").expect("a body");
            let (signature, body) = item.split_at(open);
            if SHAPES.iter().any(|s| signature.contains(s)) {
                let name = signature.split(['(', '<']).next().unwrap();
                let first = body[2..].trim_start().split_inclusive(';').next();
                let call = first.map(|s| s.strip_prefix("crate::server::").unwrap_or(s));
                found.push((
                    file.clone(),
                    name.to_string(),
                    call == Some("withhold_at_entry();"),
                ));
            }
        }
    }
    found
}

/// SECURITY: every public function shaped as a server's entry, in any file of
/// the crate, withholds a panic's payload in its first statement, or is named
/// here with why not. The unit test `every_public_way_into_a_server_withholds_first`
/// reads four files, their `pub async fn` and `pub fn router`: this one sees a
/// router under another name, a method and another file. A failure is a new way
/// into a server that prints the prompt of whoever's request panics.
#[test]
fn every_function_shaped_as_a_server_s_entry_withholds_first() {
    const OPEN: [(&str, &str); 6] = [
        // The making of an answer: no request read, no model run.
        ("e2e_gateway.rs", "refused"),
        ("e2e_gateway.rs", "refusal"),
        ("openai/error.rs", "response_with"),
        // It binds, and serves nothing.
        ("gate.rs", "bind"),
        // The egress proxy, outside the attested channel: no request of a
        // client's crosses it; `x0ne-infer` withholds in `main` before it.
        ("egress.rs", "router"),
        ("egress.rs", "serve"),
    ];
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&root, &root, &mut files);
    files.retain(|(rel, _)| !test_module(rel));
    let entries = server_entries(&files);
    let mut open: Vec<_> = entries
        .iter()
        .filter(|(_, _, withholds)| !withholds)
        .map(|(file, name, _)| (file.as_str(), name.as_str()))
        .collect();
    let held = entries.len() - open.len();
    open.sort_unstable();
    let mut named = OPEN;
    named.sort_unstable();
    assert_eq!(open, named);
    assert!(held >= 14, "the sweep finds {held} entries that withhold");
}

/// The sweep above sees an entry whatever its name, its depth and its colour,
/// and takes neither a comment nor a string for the call.
#[test]
fn the_sweep_of_server_entries_sees_each_shape_and_no_commented_call() {
    let source = r#"
pub fn app_of(state: S) -> Router {
    // crate::server::withhold_at_entry();
    Router::new()
}
impl S {
    pub async fn run(self, l: tokio::net::TcpListener) {
        "withhold_at_entry();";
    }
    pub fn unrelated(&self) -> u32 {
        0
    }
}
pub async fn held(req: Request, next: axum::middleware::Next) -> Response {
    crate::server::withhold_at_entry();
}
"#;
    let found = server_entries(&[("f.rs".into(), source.into())]);
    let seen: Vec<_> = found
        .iter()
        .map(|(_, name, w)| (name.as_str(), *w))
        .collect();
    assert_eq!(seen, [("app_of", false), ("run", false), ("held", true)]);
}

/// The name of every library opened at run time ends itself: the literal
/// carries its NUL. A binary packs its strings, and a digit laid out next reads
/// as part of the version to whoever lists the names it opens: the check of the
/// image stopped on `libnvidia-ml.so.163` (2026-12-23).
#[test]
fn a_library_opened_at_run_time_is_named_with_its_nul() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&root, &root, &mut files);
    let mut opened = Vec::new();
    for (file, text) in &files {
        for (at, call) in text.match_indices("Library::new(") {
            let argument = text[at + call.len()..].split(')').next().unwrap();
            assert!(
                argument.ends_with("\\0\""),
                "{file}: opened under {argument}, which does not end itself"
            );
            opened.push(file.as_str());
        }
    }
    assert_eq!(opened, ["nvml.rs"], "the libraries opened at run time");
}

/// SECURITY: a harmony answer is what `harmony::generate` made, whole: no
/// field of it is public, not one. The `compile_fail` example of
/// `harmony::Answer` builds one from nothing, which a single private field
/// refuses: with `channels` public, an adapter puts channels of its own under
/// the counts of a loop that never wrote them, and they are signed.
#[test]
fn no_field_of_a_harmony_answer_is_public() {
    let harmony = shipped("harmony.rs");
    let answer = &harmony[harmony.find("\npub struct Answer {").expect("the struct")..];
    let answer = code_only(&answer[..answer.find("\n}\n").unwrap()]);
    let fields: Vec<_> = answer
        .lines()
        .skip(2)
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        fields,
        [
            "channels: Channels,",
            "prompt_tokens: u32,",
            "completion_tokens: u32,"
        ]
    );
    let gives_one_away = inherent_impl(&harmony, "Answer");
    assert!(!gives_one_away.contains("&mut"), "{gives_one_away}");
}

/// The cloud TD says the whole diagnostic of weights that are public, which no
/// engine opens with a key, and leaves the sealed weights' to
/// `backend::disclosed`. A failure is a load nobody can diagnose, or a sealed
/// file's key in `/v2/ready`.
#[test]
fn the_cloud_td_vouches_for_the_load_of_public_weights_alone() {
    let main = shipped("main.rs");
    let flat: String = main.split_whitespace().collect();
    assert_eq!(
        main.matches("Disclosed(").count(),
        1,
        "one text vouched for"
    );
    assert!(
        flat.contains(
            "Weights::Public(served)=>backend.load_files(&served.weight_files(),key)\
             .map_err(|e|x0ne_infer::backend::Disclosed(format!(\"{e:#}\")).into()),\
             Weights::Sealed(bytes)=>backend.load(bytes,key),"
        ),
        "the loader of run_cloud changed what it says of a failure"
    );
}
