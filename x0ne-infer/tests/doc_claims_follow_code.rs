//! Statements of README.md, SECURITY.md and THREAT_MODEL.md held to the code:
//! each test reads the code fact first and binds the prose only while it holds.
//! A failure means a document and the code disagree: fix whichever is wrong.

use std::path::{Path, PathBuf};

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

/// Whitespace flattened, lower case: prose wraps differently from file to file.
fn flat(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// The published prose about the verifier: README, SECURITY, THREAT_MODEL
/// and docs/*.md. Run records are left out: they are dated statements of what
/// a past build printed.
fn documents() -> Vec<(String, String)> {
    let root = workspace();
    let mut paths = vec![
        root.join("README.md"),
        root.join("SECURITY.md"),
        root.join("x0ne-infer/THREAT_MODEL.md"),
    ];
    let mut docs: Vec<PathBuf> = std::fs::read_dir(root.join("docs"))
        .expect("docs/ is readable")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    docs.sort();
    paths.extend(docs);
    paths
        .into_iter()
        .map(|p| {
            let text =
                std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            (p.display().to_string(), flat(&text))
        })
        .collect()
}

fn none_says(stale: &[&str]) {
    for (name, text) in documents() {
        for s in stale {
            assert!(!text.contains(s), "{name} still says {s:?}");
        }
    }
}

/// Paragraphs, and the rows of a table one by one, flattened.
fn units(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for para in text.split("\n\n") {
        if para.trim_start().starts_with('|') {
            out.extend(para.lines().map(flat));
        } else {
            out.push(flat(para));
        }
    }
    out
}

/// The TD never reads the session expiry: `cloud_config` only refuses 0, the
/// relay stops sending past it, and the key's lease is the 24 h ceiling
/// counted from the release (`grant` passes no validity).
#[test]
fn the_td_lease_is_not_said_to_end_at_the_session_expiry() {
    if read("x0ne-infer/src/cloud_serve.rs").contains("expires_at_unix") {
        return;
    }
    assert!(
        read("x0ne-infer/src/local_api.rs").contains("expires_at_unix"),
        "the relay no longer reads the session expiry: re-read this test"
    );
    none_says(&["the lease ends at the session expiry"]);
}

/// `memfd_secret` holds the released key and the TLS key DER; the key's way in,
/// the loader's `ReleasedKey` and the receipt signing key are ordinary memory.
#[test]
fn the_memfd_secret_texts_name_the_ordinary_copies() {
    let keys = read("x0ne-infer/src/keys.rs");
    let binding = read("x0ne-infer/src/binding.rs");
    let relay = read("x0ne-infer/src/remote_verify.rs");
    let heap_released = keys.contains("material: Zeroizing<Vec<u8>>");
    let heap_signing = binding.contains("signing: SigningKey");
    let relay_copy = relay.contains("body.to_string().into_bytes()");
    for rel in ["docs/attested-channel.md", "x0ne-infer/THREAT_MODEL.md"] {
        let found: Vec<String> = units(&read(rel))
            .into_iter()
            .filter(|u| u.contains("memfd_secret"))
            .collect();
        assert!(!found.is_empty(), "{rel} no longer names memfd_secret");
        let text = found.join(" ");
        if heap_released {
            assert!(
                text.contains("releasedkey"),
                "{rel} puts the key in memfd_secret without the heap copy the loader gets (ReleasedKey)"
            );
        }
        if heap_signing {
            assert!(
                text.contains("signing key") && text.contains("ordinary heap"),
                "{rel} does not say the receipt signing key is ordinary heap"
            );
        }
        if relay_copy {
            assert!(
                text.contains("post_key") && text.contains("axum"),
                "{rel} does not name the copies on the key's way in"
            );
        }
    }
}

/// security.yml runs `cargo deny` on pushes and pull requests to `main` and
/// weekly, with no cargo-audit job; deny.toml ignores `paste`.
#[test]
fn the_audit_tools_are_described_as_ci_runs_them() {
    let sec = flat(&read("SECURITY.md"));
    if read(".github/workflows/security.yml").contains("No cargo-audit job") {
        assert!(
            !sec.contains("both run in ci on every push"),
            "SECURITY.md says cargo audit runs in CI"
        );
    }
    let paste_ignored = read("deny.toml").lines().any(|l| {
        l.split('#')
            .next()
            .unwrap_or("")
            .contains("RUSTSEC-2024-0436")
    });
    if paste_ignored {
        assert!(
            !sec.contains("not ignored — `cargo audit` reports"),
            "SECURITY.md says paste is not ignored, deny.toml ignores it"
        );
    }
}

/// `TcbStatus::accepted` admits `SWHardeningNeeded` beside `UpToDate`.
#[test]
fn the_accepted_tcb_statuses_are_the_ones_named() {
    let tcb = read("x0ne-infer/src/tcb.rs");
    let at = tcb
        .find("pub fn accepted(&self)")
        .expect("tcb.rs: TcbStatus::accepted");
    if !tcb[at..at + 200].contains("SwHardeningNeeded") {
        return;
    }
    none_says(&["the platform and the qe are up to date;"]);
}

/// The verifiers refuse every TDATTRIBUTES bit outside `TD_ATTRIBUTES_ALLOWED`,
/// not DEBUG alone: no text may still say the other bits go unjudged, and
/// docs/verification.md names MIGRATABLE among the refused.
#[test]
fn the_td_attributes_are_not_said_to_be_judged_on_debug_alone() {
    let code = read("x0ne-confidential/src/tdx_quote.rs");
    if !code.contains("pub const TD_ATTRIBUTES_ALLOWED") {
        return;
    }
    none_says(&[
        "the other attribute bits are not judged",
        "the other bits are not judged",
        "only the debug bit is checked",
    ]);
    assert!(flat(&read("docs/verification.md")).contains("migratable"));
    // Reserved bits 61:56 must be 0 (ABI 008): refused since 2026-10-24.
    if !code.contains("0xff << 56") {
        none_says(&[
            "other bits (63:56) are accepted",
            "a reserved bit with a negative or unknown impact",
        ]);
    }
}

/// Every variable `harden::LOADER_VARIABLES` and `RELEASE_LOADER_VARIABLES`
/// refuse is named in the threat model, which says what a launcher's
/// environment can no longer carry.
#[test]
fn the_refused_loader_variables_are_named_in_the_threat_model() {
    let code = read("x0ne-infer/src/harden.rs");
    let threat = read("x0ne-infer/THREAT_MODEL.md");
    for list in ["LOADER_VARIABLES", "RELEASE_LOADER_VARIABLES"] {
        let decl = format!("pub const {list}:");
        let at = code
            .find(&decl)
            .unwrap_or_else(|| panic!("harden.rs declares {list}"));
        let value = &code[at..];
        let value = &value[value.find('=').expect("=")..value.find("];").expect("];")];
        let names: Vec<&str> = value.split('"').skip(1).step_by(2).collect();
        assert!(!names.is_empty(), "no name in {list}: {value}");
        for name in names {
            assert!(
                threat.contains(&format!("`{name}`")),
                "THREAT_MODEL.md does not name {name}"
            );
        }
    }
}

/// Google's endorsement path checks the signer's validity window, not the
/// pinned root's.
#[test]
fn no_text_says_every_chain_has_every_window_checked() {
    let gce = read("x0ne-infer/src/gce_endorsement.rs");
    if gce.matches("is_valid_at").count() > 1 {
        return;
    }
    none_says(&[
        "every certificate in every chain is checked against its own validity window",
        "every certificate of every chain is checked against its own validity window",
    ]);
}

/// Cloud mode has an attested TLS channel and takes its key over it; the
/// cloud loader serves plaintext public weights and does not use that key.
#[test]
fn the_attested_channel_and_the_key_release_are_not_called_unbuilt() {
    let serve = read("x0ne-infer/src/cloud_serve.rs");
    if !serve.contains(".route(\"/v2/key\"") {
        return;
    }
    none_says(&[
        "an attested transport (plain http",
        "a key broker (v0 reads an environment variable)",
        "data in transit is out of scope today",
        "not a remote release",
    ]);
}

/// A measurements file that names registers is not described as naming none.
#[test]
fn published_measurements_are_described_as_they_are() {
    let dir = workspace().join("measurements");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("measurements/ is readable")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    for p in files {
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&p).expect("readable")).expect("json");
        let named = v["registers"].as_object().is_some_and(|m| !m.is_empty());
        let version = v["version"].as_str().expect("version");
        if named {
            none_says(&[&format!("the file of {version} names no register")]);
        }
    }
}

/// release.yml builds twice, refuses a difference and attests provenance.
#[test]
fn the_release_workflow_is_not_called_unbuilt() {
    let release = read(".github/workflows/release.yml");
    if !(release.contains("attest-build-provenance") && release.contains("cmp ")) {
        return;
    }
    none_says(&["planned (m8), nothing built"]);
}

/// A release build of this version exits 87 before collecting evidence; there
/// is no `lab` job (the lab left on 2026-11-04).
#[test]
fn the_exit_code_and_the_ci_jobs_named_exist() {
    let main = read("x0ne-infer/src/main.rs");
    let unpinned = main.find("measurements::EXIT_UNPINNED;");
    let no_evidence = main.find("return 64;");
    if let (Some(a), Some(b)) = (unpinned, no_evidence) {
        if a < b {
            none_says(&["it exits 64, whatever the features"]);
        }
    }
    let ci = read(".github/workflows/ci.yml");
    if !ci.lines().any(|l| l == "  lab:") {
        none_says(&["(job `lab`)", "ci `lab` and `image` jobs"]);
    }
}

/// A rustls version named in prose is the one Cargo.lock holds.
#[test]
fn the_rustls_version_named_is_the_locked_one() {
    let lock = read("Cargo.lock");
    let at = lock
        .find("name = \"rustls\"\n")
        .expect("Cargo.lock: rustls");
    let line = lock[at..].lines().nth(1).expect("version line");
    let version = line
        .trim_start_matches("version = \"")
        .trim_end_matches('"');
    for (name, text) in documents() {
        let mut rest = text.as_str();
        while let Some(i) = rest.find("rustls 0.") {
            let named: String = rest[i + "rustls ".len()..]
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            let named = named.trim_end_matches('.');
            assert_eq!(named, version, "{name} names rustls {named}");
            rest = &rest[i + 1..];
        }
    }
}

/// The PCK CRL and Intel's root CA CRL are read (`tcb::verify_pck_crl`,
/// `tcb::verify_root_crl`) and NRAS's OCSP `good` is required; the NRAS
/// chain's own OCSP is judged from stapled responses (below).
#[test]
fn revocations_are_not_said_to_be_unread() {
    if !read("x0ne-infer/src/tcb.rs").contains("fn verify_pck_crl") {
        return;
    }
    none_says(&[
        "revocations (intel crl, nvidia ocsp)",
        "revocations are not read",
    ]);
}

/// The NRAS signing chain's OCSP responses are judged when a document
/// staples them (`nras_ocsp::judge_chain`, 2026-10-31): no document still
/// says the chain's revocation is unchecked. What is left is said as it is:
/// no TD staples a response yet. README.md said it until 2026-12-09, when its
/// "What is left" moved to docs/limitations.md; docs/verification.md, which
/// names the policy, is held to it in its place.
#[test]
fn the_nras_chain_ocsp_is_not_said_to_be_unchecked() {
    if !read("x0ne-infer/src/nras_ocsp.rs").contains("pub fn judge_chain") {
        return;
    }
    none_says(&[
        "the ocsp of nvidia's chain is not checked",
        "the nras chain's ocsp is not read",
        "revocation of that chain is not checked",
        "revocation of the nras signing chain is not checked",
        "nras chain revocation (nvidia publishes a crl and ocsp; neither is used)",
        "the ocsp of the nras token's own chain is not read",
    ]);
    for rel in [
        "docs/limitations.md",
        "docs/verification.md",
        "x0ne-infer/THREAT_MODEL.md",
    ] {
        let text = read(rel).to_lowercase();
        assert!(
            text.contains("no td staples") || text.contains("no td fetches"),
            "{rel} does not say that no TD staples a response yet"
        );
    }
}

/// The image reference is signed and checked; `measurements/*.json` carry
/// `"signature": null`.
#[test]
fn what_is_not_signed_is_named() {
    if !read("x0ne-infer/src/reference.rs").contains("openpgp") {
        return;
    }
    none_says(&["**the reference values are measured once and not signed**"]);
}

/// A request that names no token budget gets the server's default: the API
/// page says that number.
#[test]
fn the_default_token_budget_is_the_one_the_api_page_names() {
    let request = flat(&read("x0ne-infer/src/openai/request.rs"));
    let default = request
        .split("fn default_max_tokens() -> usize { ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .expect("request.rs: default_max_tokens");
    assert!(default.parse::<usize>().is_ok(), "{default}");
    let api = flat(&read("docs/api.md"));
    assert!(
        api.contains(&format!("neither: {default} tokens")),
        "docs/api.md does not say that a request without max_completion_tokens gets {default}"
    );
}

/// x0ne Core takes the trait's default `generate_turn`, which refuses a
/// conversation: while it does, the API page says so before it describes one.
#[test]
fn a_conversation_is_not_described_as_served_while_core_keeps_none() {
    let mut core = read("x0ne-infer/src/core_backend.rs");
    let dir = workspace().join("x0ne-infer/src/core_backend");
    for e in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let p = e.expect("entry").path();
        if p.extension().is_some_and(|x| x == "rs") {
            core.push_str(&std::fs::read_to_string(&p).expect("a source of core_backend"));
        }
    }
    if core.contains("fn generate_turn") {
        return;
    }
    let api = flat(&read("docs/api.md"));
    let section = api
        .split("### `x0ne.conversation`")
        .nth(1)
        .expect("docs/api.md: the x0ne.conversation section");
    let first = section.split_once(" between turns ").map(|(_, text)| text);
    assert!(
        first.is_some_and(|text| text.starts_with("**not served in this version.**")),
        "docs/api.md describes x0ne.conversation before saying x0ne Core refuses it"
    );
}

/// `up` cannot delete the VM when it is killed (`chaos.rs` kills it and finds
/// the VM): no title says every ending deletes it.
#[test]
fn a_killed_up_is_not_said_to_delete_its_vm() {
    if !read("x0ne-engine-cloud/tests/chaos.rs").contains("fn killed_while_serving()") {
        return;
    }
    none_says(&["every way it ends deletes the vm"]);
}

/// The members of the root Cargo.toml's `[workspace]`, in order.
fn workspace_members(cargo_toml: &str) -> Vec<String> {
    toml_list(cargo_toml, "members = [").expect("Cargo.toml: workspace members")
}

/// The crates the root Cargo.toml's `[workspace]` excludes, in order.
fn workspace_excluded(cargo_toml: &str) -> Vec<String> {
    toml_list(cargo_toml, "exclude = [").unwrap_or_default()
}

/// The strings of one `key = [...]` list of the root Cargo.toml, if it has one.
fn toml_list(cargo_toml: &str, key: &str) -> Option<Vec<String>> {
    let at = cargo_toml.find(key)?;
    let rest = &cargo_toml[at + key.len()..];
    let end = rest.find(']').expect("Cargo.toml: list closed");
    Some(
        rest[..end]
            .split(',')
            .map(|m| m.trim().trim_matches('"').to_string())
            .filter(|m| !m.is_empty())
            .collect(),
    )
}

/// The rows of a text's table "The crates", header and rule left out: the
/// crate each names in `code` in its first cell, and the row itself.
fn crate_table(readme: &str) -> Vec<(String, String)> {
    let Some(at) = readme.find("\n## The crates\n") else {
        return Vec::new();
    };
    let section = &readme[at + 1..];
    let section = section.split_once("\n## ").map_or(section, |(s, _)| s);
    section
        .lines()
        .filter(|l| l.starts_with('|'))
        .skip(2)
        .filter_map(|l| {
            let cell = l.trim_start_matches('|').split('|').next()?;
            let (_, rest) = cell.split_once('`')?;
            let (name, _) = rest.split_once('`')?;
            Some((name.to_string(), l.to_string()))
        })
        .collect()
}

/// What a table "The crates" says wrong about the workspace: every
/// member and every excluded crate has one row that names it in code, no
/// other crate has one, and an excluded crate's row says it is a workspace
/// of its own.
fn crate_table_problems(members: &[String], excluded: &[String], readme: &str) -> Vec<String> {
    let mut out = Vec::new();
    let rows = crate_table(readme);
    if rows.is_empty() {
        out.push("no table under \"## The crates\" names a crate in code".to_string());
        return out;
    }
    for c in members.iter().chain(excluded) {
        match rows.iter().filter(|(name, _)| name == c).count() {
            0 => out.push(format!("the crates table has no row for {c}")),
            1 => {}
            n => out.push(format!("the crates table has {n} rows for {c}")),
        }
    }
    for (name, _) in &rows {
        if !members.contains(name) && !excluded.contains(name) {
            out.push(format!(
                "the crates table names {name}, which Cargo.toml neither lists nor excludes"
            ));
        }
    }
    for c in excluded {
        let apart = rows.iter().any(|(name, row)| {
            let row = row.to_lowercase();
            name == c && (row.contains("its own workspace") || row.contains("workspace of its own"))
        });
        if rows.iter().any(|(name, _)| name == c) && !apart {
            out.push(format!(
                "the crates table does not say that {c} is a workspace of its own"
            ));
        }
    }
    out
}

/// The table "The crates" of docs/README.md names each crate of the
/// workspace and the one Cargo.toml excludes, said to be a workspace of its
/// own, and no other; each is a directory of the tree with a Cargo.toml. The
/// table was README.md's until 2026-12-09; README.md links docs/README.md
/// for it, and holds no other copy that could drift.
#[test]
fn the_docs_index_counts_and_names_every_crate() {
    let toml = read("Cargo.toml");
    let members = workspace_members(&toml);
    let excluded = workspace_excluded(&toml);
    assert!(members.len() >= 2, "{members:?}");
    for c in members.iter().chain(&excluded) {
        assert!(
            workspace().join(c).join("Cargo.toml").is_file(),
            "Cargo.toml names {c}, which has no Cargo.toml of its own"
        );
    }
    let index = read("docs/README.md");
    let p = crate_table_problems(&members, &excluded, &index);
    assert!(p.is_empty(), "docs/README.md: {}", p.join("; "));
    assert_eq!(crate_table(&index).len(), members.len() + excluded.len());
    assert!(
        crate_table(&read("README.md")).is_empty(),
        "README.md has a crates table again: keep the one of docs/README.md"
    );
}

#[test]
fn a_crates_table_that_omits_a_crate_or_names_a_stranger_is_flagged() {
    let toml = "[workspace]\nmembers = [\"a\", \"b\"]\nexclude = [\"c\"]\nresolver = \"2\"\n";
    let members = workspace_members(toml);
    let excluded = workspace_excluded(toml);
    assert_eq!(members, ["a", "b"]);
    assert_eq!(excluded, ["c"]);
    assert!(workspace_excluded("[workspace]\nmembers = [\"a\"]\n").is_empty());
    let table = |rows: &str| {
        format!(
            "# T\n\nText.\n\n## The crates\n\n| Crate | What it does |\n|---|---|\n{rows}\n## Next\n\nMore.\n"
        )
    };
    let a = "| [`a`](a) | A. |\n";
    let b = "| [`b`](b) | B. |\n";
    let c = "| [`c`](c) | C, in its own workspace. |\n";
    let problems = |rows: &str| crate_table_problems(&members, &excluded, &table(rows));
    assert!(problems(&format!("{a}{b}{c}")).is_empty());
    assert_eq!(
        problems(&format!("{a}{c}")),
        ["the crates table has no row for b"]
    );
    assert_eq!(
        problems(&format!("{a}{b}{c}| [`d`](d) | D. |\n")),
        ["the crates table names d, which Cargo.toml neither lists nor excludes"]
    );
    assert_eq!(
        problems(&format!("{a}{b}| [`c`](c) | C. |\n")),
        ["the crates table does not say that c is a workspace of its own"]
    );
    assert_eq!(
        problems(&format!("{a}{a}{b}{c}")),
        ["the crates table has 2 rows for a"]
    );
    assert_eq!(
        crate_table_problems(&members, &excluded, "# T\n\nNo table.\n"),
        ["no table under \"## The crates\" names a crate in code"]
    );
}

/// Length padding (`padding.rs`): a stream's frame count and a whole answer's
/// bytes and time are Padme sizes above floors of 10 ticks and 16 KiB.
/// docs/api.md and the threat model name the rounding and both floors, and no
/// longer say that a stream's duration gives roughly the answer's length.
#[test]
fn the_length_padding_is_described_as_the_code_does_it() {
    let code = read("x0ne-infer/src/padding.rs");
    if !code.contains("pub fn padme(") {
        return;
    }
    assert!(
        code.contains("pub const MIN_TICKS: u64 = 10;")
            && code.contains("pub const MIN_WHOLE_BYTES: u64 = 16 * 1024;"),
        "a floor changed: say so in docs/api.md and THREAT_MODEL.md, then here"
    );
    none_says(&[
        "its duration, which gives roughly the answer's length",
        "its duration and roughly the answer's length",
        // The role frame goes with the 200 and the tenth frame 0.9 s later.
        "comes one second after the 200",
        // The turn holds the place: a full queue's 503s stop when it ends.
        "queue place is given back before that wait",
        "an error's body, which is not padded",
    ]);
    let capped = code.contains("pub const MAX_TICKS: u64 = 8_704;");
    let turns = code.contains("pub struct Turns(");
    for doc in ["docs/api.md", "x0ne-infer/THREAT_MODEL.md"] {
        let text = flat(&read(doc));
        for says in [
            "padme",
            "at least 10 frames",
            "at least 16 kib",
            "one second",
            "x0ne-pad",
        ] {
            assert!(text.contains(says), "{doc} does not say {says:?}");
        }
        assert!(
            !capped || (text.contains("8704") && text.contains("870.4 s")),
            "{doc} does not say that a stream stops at 8704 frames"
        );
        // One answer at a time, the next starting when the turn ends.
        assert!(
            !turns || text.contains("the model's turn"),
            "{doc} does not say that a chat runs in the model's turn"
        );
    }
}

/// The TD judges the owner's grant end on its own wall clock (`st.clock`, the
/// guest's, which the host sets) and the relay never compares it with its
/// own: no text says the TD stops at `not_after_unix` without that clock.
#[test]
fn the_grant_end_is_said_to_rest_on_the_tds_clock() {
    let serve = read("x0ne-infer/src/cloud_serve.rs");
    if !serve.contains("grant.check(&st.config.config, (st.clock)())") {
        return;
    }
    none_says(&[
        "stops serving at it",
        "serves at most until that expiry",
        "serves at most until the grant's expiry",
        "serves no request past",
    ]);
    let doc = flat(&read("docs/model-key.md"));
    for said in [
        "the td judges the grant's end on its own wall clock, and the host provides that clock",
        "never compares the td's clock with its own",
        "d more seconds of service past `not_after_unix`",
    ] {
        assert!(
            doc.contains(said),
            "docs/model-key.md no longer says {said:?}"
        );
    }
}

/// The status line of README.md, docs/cloud.md and docs/attested-channel.md:
/// the first paragraph, or table row, that says whether this tree pins the
/// archive key (other lines name the archive key too).
fn status_unit(rel: &str) -> String {
    units(&read(rel))
        .into_iter()
        .find(|u| u.contains("pins no archive key") || u.contains("pins the x0ne archive key"))
        .unwrap_or_else(|| panic!("{rel} says nowhere whether it pins the archive key"))
}

/// While `transparency::RELEASE` is None, a release relay refuses every
/// reference with 100 even once the archive key is pinned (`bin/proxy.rs`
/// checks the key, then the log): each status line that says why the cloud
/// path does not start names the log and its 100 too.
#[test]
fn the_cloud_status_names_the_transparency_log_while_none_is_pinned() {
    let tlog = read("x0ne-infer/src/transparency.rs");
    if !tlog.contains("pub const RELEASE: Option<Pin> = None;") {
        return;
    }
    for rel in ["README.md", "docs/cloud.md", "docs/attested-channel.md"] {
        let status = status_unit(rel);
        assert!(
            status.contains("no transparency log") && status.contains("100"),
            "{rel}: the status line does not say that no transparency log is pinned (exit \
             100): {status}"
        );
    }
}

/// While `transparency::RELEASE` is None, the texts that say this tree pins
/// no log say what a release relay built from it does, and say it of the
/// relay (x0ne-sdk holds a reference to its size caps first): `bin/proxy.rs`
/// checks the archive key before the log, so it refuses every reference
/// with 99 while no archive key is pinned, and with 100 once one is.
#[test]
fn the_texts_that_say_no_log_is_pinned_name_99_before_100() {
    let tlog = read("x0ne-infer/src/transparency.rs");
    if !tlog.contains("pub const RELEASE: Option<Pin> = None;") {
        return;
    }
    let proxy = read("x0ne-infer/src/bin/proxy.rs");
    let checks = &proxy[proxy
        .find("// No pin, no reference can pass")
        .expect("bin/proxy.rs: the check of the pins before the reference")..];
    let (key, log) = (checks.find(".key()"), checks.find("tlog.policy()"));
    assert!(
        matches!((key, log), (Some(k), Some(l)) if k < l),
        "bin/proxy.rs no longer checks the archive key before the log: re-read this test"
    );
    for rel in ["docs/cloud.md", "x0ne-infer/THREAT_MODEL.md"] {
        let unit = units(&read(rel))
            .into_iter()
            .find(|u| u.contains("this source tree pins no log"))
            .unwrap_or_else(|| panic!("{rel} says nowhere that this tree pins no log"));
        assert!(
            unit.contains(
                "a release relay built from it refuses every reference, with 99 while the \
                 archive key is not pinned and with 100 once it is"
            ),
            "{rel}: what a release relay that pins no log does, 99 and 100: {unit}"
        );
    }
}

/// What x0ne-sdk does with a reference while its build pins no archive key
/// and no log: `reference::admit_offline` holds the reference, its
/// signature and its log proof to their size caps before it asks for the
/// pins, so one past a cap is refused with that cap's code (89, 99, 100)
/// before the 99 of the missing key. The SDK's texts say so where they say
/// what such a build does: the doc of `attest::admit_reference` and
/// docs/sdk-e2e.md.
#[test]
fn the_sdk_texts_name_the_size_caps_before_99() {
    let reference = read("x0ne-infer/src/reference.rs");
    let admit = &reference[reference
        .find("pub fn admit_offline(")
        .expect("reference.rs: admit_offline")..];
    let admit = &admit[..admit.find("\n}\n").expect("the end of admit_offline")];
    let pins = admit
        .find("admit_signed(")
        .expect("admit_offline runs admit_signed");
    for (cap, code) in [
        ("MAX_BYTES", "LoadError::Unusable"),
        (
            "crate::openpgp::MAX_SIGNATURE_BYTES",
            "LoadError::Signature",
        ),
        (
            "crate::transparency::MAX_PROOF_BYTES",
            "LoadError::NotLogged",
        ),
    ] {
        let at = admit
            .find(&format!("> {cap}"))
            .unwrap_or_else(|| panic!("admit_offline no longer checks {cap}: re-read this test"));
        assert!(
            at < pins && admit[at..pins].contains(code),
            "admit_offline no longer refuses past {cap} with {code} before the pins: re-read \
             this test"
        );
    }
    let attest = read("x0ne-sdk/src/attest.rs");
    let doc_end = attest
        .find("\npub fn admit_reference(")
        .expect("attest.rs: admit_reference");
    let doc: Vec<&str> = attest[..doc_end]
        .lines()
        .rev()
        .take_while(|l| l.starts_with("///"))
        .map(|l| l.trim_start_matches('/'))
        .collect();
    let doc = doc.into_iter().rev().collect::<Vec<_>>().join("\n");
    for (rel, text) in [
        ("x0ne-sdk/src/attest.rs (admit_reference)", flat(&doc)),
        ("docs/sdk-e2e.md", flat(&read("docs/sdk-e2e.md"))),
    ] {
        let at = text
            .find("pins no key and no log")
            .unwrap_or_else(|| panic!("{rel}: no longer says what a build that pins nothing does"));
        assert!(
            text[at..].starts_with(
                "pins no key and no log, and refuses every reference: past a size cap with \
                 that cap's code first (the reference's 89, its signature's 99, its log \
                 proof's 100), else with 99"
            ),
            "{rel}: what a build that pins nothing does names the size caps before 99: {}",
            &text[at..text.len().min(at + 300)]
        );
    }
}

/// The client build docs/cloud.md gives ("## Building") is the one `make ci`
/// runs (step `build-cloud`, lane c) and the GitHub workflow runs, its
/// `cloud --help` included: a documented command that no CI builds rots.
#[test]
fn the_cloud_build_documented_is_the_one_ci_runs() {
    let doc = read("docs/cloud.md");
    let building = &doc[doc
        .find("\n## Building\n")
        .expect("docs/cloud.md: ## Building")..];
    let block = &building[building.find("```sh\n").expect("a sh block") + 6..];
    let mut lines = block.lines();
    let (build, help) = (lines.next().unwrap(), lines.next().unwrap());
    assert!(
        build.starts_with("cargo build --locked --release "),
        "{build}"
    );
    assert_eq!(help, "target/release/x0ne-engine cloud --help");

    let inside = read("ci/inside.sh");
    for list in ["STEPS=", "LANE_C="] {
        let line = inside
            .lines()
            .find(|l| l.starts_with(list))
            .unwrap_or_else(|| panic!("ci/inside.sh: {list}"));
        assert!(
            line.split(['"', ' ', '}']).any(|w| w == "build-cloud"),
            "{line}"
        );
    }
    let step = inside
        .lines()
        .find(|l| l.trim_start().starts_with("build-cloud)"))
        .expect("ci/inside.sh: build-cloud)");
    assert!(
        step.contains(build) && step.contains("release/x0ne-engine cloud --help"),
        "{step}"
    );
    let gh = read(".github/workflows/ci.yml");
    assert!(
        gh.contains(build) && gh.contains(help),
        ".github/workflows/ci.yml does not run the documented build"
    );
}

/// The first session docs/cloud.md gives ("A first session needs", up to the
/// next section) names every file the relay reads next to a reference, the
/// signature and the transparency-log proof, wherever it lists the files to
/// get, keep and install: a recipe that leaves one out gives a reference the
/// relay refuses.
#[test]
fn the_first_session_names_every_file_read_next_to_the_reference() {
    let reference = Path::new("x0ne-cvm-<V>.json");
    let beside = [
        x0ne_infer::reference::signature_path(reference),
        x0ne_infer::transparency::proof_path(reference),
    ];
    let doc = read("docs/cloud.md");
    let at = doc
        .find("A first session needs")
        .expect("docs/cloud.md: A first session needs");
    let end = doc[at..].find("\n## ").expect("a section after it");
    let recipe = &doc[at..at + end];
    let keep = flat(&recipe[recipe.find("Keep the").expect("Keep the")..]);
    let keep = &keep[..keep.find("next to the").expect("next to the")];
    let install = flat(
        &recipe[recipe
            .find("To drop `--reference`")
            .expect("To drop `--reference`")..],
    );
    for file in &beside {
        let name = file.to_str().expect("an ASCII name");
        assert!(
            recipe.contains(&format!("`{name}`")),
            "docs/cloud.md, first session: {name} is not among the files to get"
        );
        let suffix = format!("`{}`", &name[reference.as_os_str().len()..]);
        assert!(
            keep.contains(&suffix),
            "docs/cloud.md, first session: {suffix} is not kept next to the reference: {keep}"
        );
        assert!(
            install.contains(&suffix),
            "docs/cloud.md, first session: {suffix} is not installed with the reference"
        );
    }
}

/// The log's lock is a file in the log's directory (`tlog_ops::lock_log`),
/// but no part of the log: docs/cloud.md and the module that makes it say
/// that the published log leaves it out.
#[test]
fn the_log_lock_is_said_to_stay_out_of_the_published_log() {
    let ops = read("x0ne-infer/src/tlog_ops.rs");
    assert!(
        ops.contains("dir.join(\".lock\")"),
        "tlog_ops no longer locks <log-dir>/.lock: fix this test and the texts"
    );
    let said = "`<log-dir>/.lock` is not part of the published log";
    assert!(
        flat(&read("docs/cloud.md")).contains(&said.to_lowercase()),
        "docs/cloud.md does not say {said:?}"
    );
    let module = &ops[..ops.find("\nuse ").expect("the module's imports")];
    assert!(
        flat(&module.replace("//!", "")).contains("not part of the published log"),
        "tlog_ops' module documentation does not say the lock is not published"
    );
}

/// The archive key is described where it is cited: no public text points
/// at an archive key document, which this tree does not hold.
#[test]
fn no_public_text_cites_an_archive_key_document() {
    let mut texts = documents();
    for rel in [
        "FEATURES.md",
        "FEATURES.toml",
        "CHANGELOG.md",
        "scripts/pin-archive-key.sh",
        "x0ne-infer/src/archive_key.rs",
    ] {
        texts.push((rel.to_string(), flat(&read(rel))));
    }
    for (name, text) in texts {
        assert!(
            !text.contains("archive key document"),
            "{name} cites an archive key document"
        );
    }
}

/// A planned feature has no run to show: its proof is the text that
/// announces it, and a reader of this repository can open that text. No
/// planned entry of FEATURES.toml is proven by a document of x0ne OS, which
/// this tree does not hold.
#[test]
fn a_planned_feature_is_announced_by_a_text_of_this_tree() {
    let toml = read("FEATURES.toml");
    let mut planned = 0;
    for entry in toml.split("[[feature]]").skip(1) {
        let field = |name: &str| {
            entry
                .lines()
                .find_map(|l| l.strip_prefix(&format!("{name} = \"")))
                .unwrap_or_default()
                .trim_end_matches('"')
        };
        if !field("level").starts_with("planned") {
            continue;
        }
        planned += 1;
        let proof = field("proof").to_lowercase();
        assert!(
            !proof.contains("x0ne-os") && !proof.contains("x0ne os"),
            "FEATURES.toml, {}: a planned feature proven by an x0ne OS document: {proof}",
            field("id")
        );
    }
    assert!(planned > 0, "FEATURES.toml: no planned entry was read");
}

/// A text says what a thing is where a reader cannot open it: these
/// passages pointed at a launcher script and at package files of x0ne OS,
/// whose repository is not public, and at a record of a run kept elsewhere
/// (the run is in docs/hardware-runs.md). They stay gone. The README's
/// sentence moved to docs/hardware-runs.md on 2026-12-03, where it names
/// the list of the runs on that page.
#[test]
fn three_pointers_a_reader_cannot_follow_stay_gone() {
    for (rel, gone) in [
        ("CHANGELOG.md", "scripts/microvm-gpu-run.sh"),
        ("docs/models.md", "scripts/microvm-gpu-run.sh"),
        (
            "CHANGELOG.md",
            "verified the answer's receipt (its record is kept outside this repository)",
        ),
        (
            "README.md",
            "verified the answer's receipt (its record is kept outside this repository)",
        ),
        (
            "docs/hardware-runs.md",
            "verified the answer's receipt (its record is kept outside this repository)",
        ),
        ("docs/cloud.md", "x0ne-os `packages/*.ctl`"),
    ] {
        assert!(
            !flat(&read(rel)).contains(gone),
            "{rel} points at {gone:?} again"
        );
    }
    // The run whose record was kept elsewhere is named where it is told.
    for (rel, record) in [
        ("CHANGELOG.md", "docs/hardware-runs.md"),
        (
            "docs/hardware-runs.md",
            "#proven-on-hardware-versus-merely-implemented",
        ),
    ] {
        let text = flat(&read(rel));
        let at = text
            .find("the sdk sealed one question and verified the answer's receipt")
            .unwrap_or_else(|| panic!("{rel}: the sentence about the SDK is gone"));
        assert!(
            text[at..at + 160].contains(record),
            "{rel}: the SDK's sealed question names no record of this tree"
        );
    }
}

/// The passages of `text` that invoke evidence kept where a reader cannot
/// reach it: a sentence that says "outside this repository", "not in the
/// repo", "not part of this repository" or the like, in any case, and names a piece of evidence (an
/// attestation, a record, a response, a console, a transcript, a journal, a
/// quote, a receipt, a log) before or after those words. The sentence runs between
/// full stops, parentheses included, and is read 300 bytes at most on each
/// side.
fn evidence_out_of_reach(text: &str) -> Vec<String> {
    const EVIDENCE: [&str; 8] = [
        "attestation",
        "record",
        "response",
        "console",
        "transcript",
        "journal",
        "quote",
        "receipt",
    ];
    // "outside this repository" and its other wordings: one of WHERE, one
    // of WHICH, one of WHAT, the last one ending its word ("the repo" and
    // "the repository's", not "the reporting").
    const WHERE: [&str; 9] = [
        "outside of",
        "outside",
        "not in",
        "not part of",
        "not kept in",
        "not stored in",
        "not published in",
        "absent from",
        "missing from",
    ];
    const WHICH: [&str; 3] = ["this", "the", "our"];
    const WHAT: [&str; 2] = ["repository", "repo"];
    const OTHERWISE: [&str; 2] = ["kept elsewhere", "not published here"];
    let text = flat(text).to_lowercase();
    // The nearest character boundary at or after `i`.
    let boundary = |mut i: usize| {
        while !text.is_char_boundary(i) {
            i += 1;
        }
        i
    };
    let mut markers: Vec<String> = OTHERWISE.iter().map(ToString::to_string).collect();
    for place in WHERE {
        for which in WHICH {
            for what in WHAT {
                markers.push(format!("{place} {which} {what}"));
            }
        }
    }
    // One finding per sentence, whatever the number of its markers.
    let mut spans = std::collections::BTreeSet::new();
    for marker in &markers {
        for (at, _) in text.match_indices(marker.as_str()) {
            let after = at + marker.len();
            if text[after..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric())
            {
                continue;
            }
            let start = text[..at].rfind(". ").map_or(0, |i| i + 2);
            let start = boundary(start.max(at.saturating_sub(300)));
            let end = text[after..].find(". ").map_or(text.len(), |i| after + i);
            let end = boundary(end.min(after + 300).min(text.len()));
            let named = |part: &str| {
                part.split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|word| {
                        word == "log"
                            || word == "logs"
                            || EVIDENCE.iter().any(|e| word.starts_with(e))
                    })
            };
            if named(&text[start..at]) || named(&text[after..end]) {
                spans.insert((start, end));
            }
        }
    }
    let found = spans
        .into_iter()
        .map(|(start, end)| format!("\"{}\"", &text[start..end]))
        .collect();
    found
}

/// `x0ne-engine-tlog check-log-pin` reads a pin file through
/// `transparency::pinned_shape`, which takes the pin of a rehearsal; a
/// build reads its pin through `transparency::pinned`, which refuses one.
/// Each text that says what `check-log-pin` runs names the reader of the
/// shape, and none calls it the reader a build runs.
#[test]
fn check_log_pin_is_said_to_read_the_shape_of_a_pin() {
    let ops = read("x0ne-infer/src/tlog_ops.rs");
    let policy = ops
        .find("fn policy(")
        .expect("tlog_ops.rs: PinFile::policy is gone");
    assert!(
        ops[policy..policy + 400].contains("transparency::pinned_shape("),
        "check-log-pin no longer reads through pinned_shape: the texts below say it does"
    );
    // The usage the tool prints names no function: it says the shape.
    let usage = flat(&read("x0ne-infer/src/bin/tlog.rs"));
    assert!(
        !usage.contains("the reader a build that pins"),
        "x0ne-infer/src/bin/tlog.rs: check-log-pin is called the reader of a build"
    );
    assert!(
        usage.contains("the reader of the shape of a pinned log")
            && usage.contains("a rehearsal name is taken here and refused by a build"),
        "x0ne-infer/src/bin/tlog.rs: the usage of check-log-pin does not say it reads the shape"
    );
    for rel in [
        "docs/cloud.md",
        "CHANGELOG.md",
        "scripts/pin-transparency-log.sh",
    ] {
        // Comment marks of the script are dropped with the line breaks.
        let text = flat(&read(rel).replace("\n# ", "\n"));
        assert!(
            !text.contains("the reader a build that pins"),
            "{rel}: check-log-pin is called the reader of a build"
        );
        // The text from 40 bytes before `at` to 40 bytes after `at + len`.
        let around = |at: usize, len: usize| {
            let from = (0..=at.saturating_sub(40))
                .rev()
                .find(|i| text.is_char_boundary(*i))
                .unwrap_or(0);
            let to = ((at + len + 40).min(text.len())..=text.len())
                .find(|i| text.is_char_boundary(*i))
                .unwrap_or(text.len());
            &text[from..to]
        };
        let mut told = false;
        for (at, name) in text.match_indices("transparency::pinned") {
            let near = around(at, name.len());
            if text[at + name.len()..].starts_with("_shape") {
                told |= near.contains("check-log-pin");
            } else {
                assert!(
                    !near.contains("check-log-pin"),
                    "{rel}: check-log-pin is said to run `transparency::pinned`: \"{near}\""
                );
            }
        }
        assert!(
            told,
            "{rel}: no text names `transparency::pinned_shape` next to check-log-pin"
        );
    }
}

/// README.md and every Markdown file of this tree it reaches by links,
/// through any number of documents: a Markdown link or an `href`, read
/// from the directory of the document that holds it; a link to a directory
/// of the tree is its README.md, the page a reader is shown there. Sorted,
/// each once.
fn readme_and_the_documents_it_links() -> Vec<String> {
    let mut docs = std::collections::BTreeSet::from(["README.md".to_string()]);
    let mut unread = vec!["README.md".to_string()];
    while let Some(doc) = unread.pop() {
        let text = read(&doc);
        let dir = Path::new(&doc).parent().unwrap_or(Path::new(""));
        for opening in ["](", "href=\""] {
            for (at, _) in text.match_indices(opening) {
                let target = &text[at + opening.len()..];
                let end = target.find([')', '"', ' ', '#']).unwrap_or(target.len());
                let target = &target[..end];
                if target.is_empty() || target.contains("://") || target.starts_with('/') {
                    continue;
                }
                // The path from the top of the tree, without . and ..; a
                // link that leaves the tree is not followed.
                let mut names: Vec<&str> = Vec::new();
                let mut inside = true;
                for name in dir
                    .iter()
                    .filter_map(|n| n.to_str())
                    .chain(target.split('/'))
                {
                    match name {
                        "" | "." => {}
                        ".." => inside &= names.pop().is_some(),
                        name => names.push(name),
                    }
                }
                if !inside || names.is_empty() {
                    continue;
                }
                let mut rel = names.join("/");
                if workspace().join(&rel).is_dir() {
                    rel.push_str("/README.md");
                }
                if Path::new(&rel).extension().is_some_and(|e| e == "md")
                    && workspace().join(&rel).is_file()
                    && docs.insert(rel.clone())
                {
                    unread.push(rel);
                }
            }
        }
    }
    docs.into_iter().collect()
}

/// README.md and the documents it reaches by links (CHANGELOG.md,
/// docs/hardware-runs.md, the README.md of a directory of results and the
/// others) invoke no evidence a reader cannot reach: a
/// record, a recording, the responses or a console of a run said to be
/// kept outside this repository, or not in it, in whatever words. A run is
/// told where its account is (docs/hardware-runs.md), or the text says
/// that no record of it is published.
#[test]
fn no_evidence_is_invoked_that_a_reader_cannot_reach() {
    let docs = readme_and_the_documents_it_links();
    for must in [
        "README.md",
        "CHANGELOG.md",
        "docs/hardware-runs.md",
        "bench/results/2026-11-04-h100-tdx-cc-core-e2e/README.md",
        "x0ne-infer/tests/VENDORED.md",
    ] {
        assert!(
            docs.iter().any(|d| d == must),
            "{must} is not read: {docs:?}"
        );
    }
    let mut found = Vec::new();
    for rel in &docs {
        for passage in evidence_out_of_reach(&read(rel)) {
            found.push(format!("{rel}: {passage}"));
        }
    }
    assert!(
        found.is_empty(),
        "evidence a reader cannot reach is invoked:\n{}",
        found.join("\n")
    );
}

/// The guard above catches the ways of saying it, and no more: each
/// sentence of the first list invokes a piece a reader cannot open, none of
/// the second does. A character of several bytes near the words is read as
/// any other.
#[test]
fn the_guard_on_evidence_out_of_reach_catches_the_variants() {
    for caught in [
        "The run passed; the records are kept outside this repository.",
        "Every answer carried a receipt (the receipts are kept outside of the repository).",
        "The event log of that run is not in this repository.",
        "Kept outside this repository: the quote and the serial console.",
        "The record (signed by the operator) is kept outside the repository.",
        "The responses of the run, 49 of them, three at once, each verified by the relay \
         before it answered the caller and counted by the client, are kept elsewhere.",
        "Ran on H100 \u{2014} verdict VERIFIED \u{2026} the transcript, \u{2016}long\u{2016} as it \
         is, with every line of the serial port of the machine, is not published here.",
        "The Record Of That Run Is Kept Outside This Repository.",
        "The run's attestation document is kept outside this repository.",
    ] {
        assert_eq!(evidence_out_of_reach(caught).len(), 1, "{caught}");
    }
    for quiet in [
        "A check outside this repository, the site's, reads the same file.",
        "The catalog lists models. Nothing outside this repository is needed to build it.",
        "No record of that run is published.",
        "The account of each run is in docs/hardware-runs.md, with its event log.",
        "The changelog is not in this repository's archive.",
        "The transparency log is read at its pinned location. A relay built outside this \
         repository pins its own.",
        "\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}\u{2014}x a build outside this repository.",
    ] {
        assert_eq!(evidence_out_of_reach(quiet), Vec::<String>::new(), "{quiet}");
    }
}

/// The guard reads other words for the same thing ("the repo", "not part
/// of", "not kept in"), and a sentence longer than its window of 300 bytes:
/// the window is cut at a character, wherever a character of several bytes
/// falls, and a piece of evidence named further away than the window is
/// not seen (the limit of the guard, stated here).
#[test]
fn the_guard_on_evidence_out_of_reach_reads_long_sentences_and_other_words() {
    for caught in [
        "The record of the run is kept outside the repo.",
        "The receipts are outside of this repo, with the console.",
        "The quote is not part of this repository.",
        "The responses are not part of the repository.",
        "The serial console is not kept in this repository.",
        "The transcript is not in this repo.",
        "The journal is absent from this repository.",
        "The event log is stored outside our repository.",
    ] {
        assert_eq!(evidence_out_of_reach(caught).len(), 1, "{caught}");
    }
    for quiet in [
        "The record is outside the reporting period of this page.",
        "This crate is not part of the repository's default build.",
    ] {
        assert_eq!(
            evidence_out_of_reach(quiet),
            Vec::<String>::new(),
            "{quiet}"
        );
    }
    // Two-byte characters fill the window on each side: with one more byte
    // before them or not, the edge of the window falls inside a character
    // in one case and between two in the other.
    let filler = "\u{e9}".repeat(200);
    for shift in ["", "a"] {
        let before = format!("{shift}The {filler} record is kept outside this repository.");
        assert!(before.len() > 300);
        assert_eq!(evidence_out_of_reach(&before).len(), 1, "{shift:?} before");
        let after = format!("{shift}Kept outside this repository: the record {filler} of it.");
        assert_eq!(evidence_out_of_reach(&after).len(), 1, "{shift:?} after");
        let long_after =
            format!("{shift}Kept outside this repository, {filler} x{shift} the record.");
        assert_eq!(
            evidence_out_of_reach(&long_after),
            Vec::<String>::new(),
            "{shift:?}: further than the window"
        );
        let long_before =
            format!("{shift}The record {filler} x{shift} is kept outside this repository.");
        assert_eq!(
            evidence_out_of_reach(&long_before),
            Vec::<String>::new(),
            "{shift:?}: further than the window"
        );
    }
}

/// The `.rs` files under `dir`, a directory of the workspace, recursively.
fn rust_files(dir: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut todo = vec![workspace().join(dir)];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display())) {
            let p = e.expect("entry").path();
            if p.is_dir() {
                todo.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    out
}

/// The measurements published for a release (`measurements/<version>.json`)
/// are pinned by `x0ne-infer`, the server in the VM image: its `main.rs`
/// alone resolves them (`measurements::resolve`), and no binary the release
/// archive ships (`x0ne-engine`, `x0ne-engine-proxy`, `x0ne-engine-cloud`,
/// `x0ne`) names the file or takes `--expect-measurement`; the relay pins the
/// image through the signed reference. While that holds, no text may say the
/// file is built into the clients, and docs/verification.md says what the
/// relay pins instead.
#[test]
fn the_measurements_file_is_said_to_be_the_servers_not_the_shipped_clients() {
    let main = workspace().join("x0ne-infer/src/main.rs");
    let mut files = rust_files("x0ne-infer/src");
    files.extend(rust_files("x0ne-engine-cloud/src"));
    files.extend(rust_files("x0ne-cli/src"));
    let resolving: Vec<_> = files
        .iter()
        .filter(|p| std::fs::read_to_string(p).is_ok_and(|t| t.contains("measurements::resolve(")))
        .collect();
    let shipped = [
        "x0ne-infer/src/bin/engine.rs",
        "x0ne-infer/src/bin/proxy.rs",
        "x0ne-engine-cloud/src/main.rs",
        "x0ne-cli/src/main.rs",
    ];
    if resolving != [&main]
        || shipped
            .iter()
            .any(|f| read(f).contains("expect-measurement"))
    {
        return;
    }
    none_says(&[
        "built into server and clients",
        "built into the clients",
        "or the client's own `--expect-measurement`",
    ]);
    let v = flat(&read("docs/verification.md"));
    assert!(
        v.contains("`x0ne-engine-proxy`")
            && v.contains("takes no `--expect-measurement`")
            && v.contains("the signed image reference"),
        "docs/verification.md does not say that the relay pins the image through the signed \
         reference, with no measurements file and no --expect-measurement"
    );
}
