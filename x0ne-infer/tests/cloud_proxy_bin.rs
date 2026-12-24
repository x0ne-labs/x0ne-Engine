//! `x0ne-engine-proxy` as a process: usage errors exit 2 before anything,
//! a reference not signed by the pinned archive key (the TEST key in a
//! debug test build, `test-archive-key`) exits 99 speaking the protocol,
//! one absent from the pinned transparency log (the TEST log) exits 100,
//! an unusable reference exits 89 speaking the protocol, a non-loopback
//! `--listen` is refused before a config is announced, and a closed stdin
//! after the config stops the relay with exit 2 (I4: unexpected end of the
//! control stream is a failure). Colors go to stderr only, when forced or
//! on a terminal. A release test build pins `RELEASE`, not the TEST key:
//! there, only the usage tests and the 99 of an unpinned build run.

use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_x0ne-engine-proxy");

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A reference of the documented shape, written where the test says, and
/// its `.sig` by the TEST archive key this test build pins.
/// A v2 reference the relay admits, values fake, RTMR0 pinned to the
/// endorsed firmware (`gce-endorsed`), signed by the TEST key and logged.
fn reference_file(dir: &std::path::Path) -> std::path::PathBuf {
    reference_file_with(
        dir,
        serde_json::json!({
            "policy": "gce-endorsed",
            "events_sha384": {"a3-highgpu-1g": ["c0".repeat(48), "firmware:cfv", "c2".repeat(48)]},
        }),
    )
}

/// [`reference_file`] with `rtmr0` as given.
fn reference_file_with(dir: &std::path::Path, rtmr0: serde_json::Value) -> std::path::PathBuf {
    let root_spki = x0ne_infer::remote_verify::Anchors::production()
        .gce_root_spki_sha256_hex()
        .unwrap();
    let body = serde_json::json!({
        "schema": x0ne_infer::reference::SCHEMA, "provider": "gcp", "tee": "intel-tdx",
        "image": {"name": "x0ne-cvm", "version": "0.1.0", "gcp_image": "x0ne-cvm-0-1-0",
                  "disk_tar_sha256": "0".repeat(64), "source": {"x0ne_os": "test"}},
        "mrtd": {"policy": "gce-launch-endorsement", "root_spki_sha256": root_spki, "ram_gib": {"a3-highgpu-1g": 0}},
        "rtmr0": rtmr0,
        "rtmr1": {"policy": "eventlog", "gpt_event_sha384": "a1".repeat(48), "boot_applications_sha384": ["aa".repeat(48)]},
        "rtmr2": {"policy": "eventlog", "events_sha384": {".linux": "b1".repeat(48)}},
        "rtmr3": {"policy": "zero"},
        "td_attributes": {"debug": false}
    });
    let path = dir.join("x0ne-cvm-0.1.0.json");
    let bytes = serde_json::to_vec_pretty(&body).unwrap();
    let sig = x0ne_infer::archive_key::test_key::sign(&bytes, now() as u32 - 60);
    std::fs::write(&path, &bytes).unwrap();
    std::fs::write(x0ne_infer::reference::signature_path(&path), sig).unwrap();
    // In the TEST transparency log a debug relay pins, next to the file.
    x0ne_infer::transparency::test_log::log_reference(&path, now() - 60).unwrap();
    path
}

fn run(args: &[&str], stdin: Stdio, dir: &std::path::Path) -> (i32, String, String) {
    run_with(args, stdin, dir, &[])
}

/// As [`run`], with only `vars` and the two directories in its environment.
fn run_with(
    args: &[&str],
    stdin: Stdio,
    dir: &std::path::Path,
    vars: &[(&str, &str)],
) -> (i32, String, String) {
    let mut cmd = Command::new(BIN);
    if !vars.is_empty() {
        cmd.env_clear().envs(vars.iter().copied());
    }
    let child = cmd
        .args(args)
        .env("XDG_RUNTIME_DIR", dir.join("run"))
        .env("XDG_STATE_HOME", dir.join("state"))
        .stdin(stdin)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    // Both pipes at once: on 2026-10-28 a usage error (4.7 KB on stderr) hung
    // here, stdout read first, the pipe cut to one 4 KiB page under load.
    let o = child.wait_with_output().unwrap();
    let text = |b: Vec<u8>| String::from_utf8(b).unwrap();
    (
        o.status.code().unwrap_or(-1),
        text(o.stdout),
        text(o.stderr),
    )
}

fn valid_args(reference: &str, listen: &str) -> Vec<String> {
    [
        "--protocol",
        "1",
        "--provider",
        "gcp",
        "--machine-type",
        "a3-highgpu-1g",
        "--model",
        "qwen3:0.6b",
        "--expires-at-unix",
        &(now() + 3600).to_string(),
        "--listen",
        listen,
        "--reference",
        reference,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

#[test]
fn help_and_version_answer_on_any_machine() {
    let dir = tempfile::tempdir().unwrap();
    let (code, out, _) = run(&["--help"], Stdio::null(), dir.path());
    assert_eq!(code, 0);
    assert!(
        out.contains("x0ne-engine-proxy") && out.contains("--protocol"),
        "{out}"
    );
    let (code, out, _) = run(&["--version"], Stdio::null(), dir.path());
    assert_eq!(code, 0);
    assert!(out.starts_with("x0ne-engine-proxy "), "{out}");
}

#[test]
fn usage_errors_exit_2_before_anything_runs() {
    let dir = tempfile::tempdir().unwrap();
    let (code, out, err) = run(&[], Stdio::null(), dir.path());
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--protocol is required"), "{err}");
    assert!(out.is_empty());
    let (code, _, err) = run(&["--protocol", "2"], Stdio::null(), dir.path());
    assert_eq!(code, 2);
    assert!(err.contains("speaks 1"), "{err}");
    let (code, _, err) = run(
        &["--protocol", "1", "--insecure"],
        Stdio::null(),
        dir.path(),
    );
    assert_eq!(code, 2);
    assert!(err.contains("unknown argument"), "{err}");
    assert!(!dir.path().join("run").exists() && !dir.path().join("state").exists());
}

/// A model owner's release policy for `model`, in `dir`: images and
/// hashes fake, valid in form.
fn policy_file(dir: &std::path::Path, model: &str) -> std::path::PathBuf {
    let path = dir.join(format!("policy-{}.json", model.replace(':', "-")));
    let policy = serde_json::json!({
        "schema": x0ne_infer::model_key::POLICY_SCHEMA,
        "model": model,
        "sealed_sha256": "33".repeat(32),
        "weights_sha256": "44".repeat(32),
        "images": [{"mrtd": "aa".repeat(48), "rtmr1": "bb".repeat(48), "rtmr2": "cc".repeat(48)}],
        "tcb": ["UpToDate"],
        "require_gpu": true,
        "not_after_unix": now() + 7200,
    });
    std::fs::write(&path, serde_json::to_vec(&policy).unwrap()).unwrap();
    path
}

/// `--owner-key-from-client`: the model owner's own SDK releases the key,
/// so the relay holds none. Beside `--model-key` it is a usage error (2)
/// before anything is read or written.
#[test]
fn the_flag_is_refused_with_model_key() {
    let dir = tempfile::tempdir().unwrap();
    let policy = policy_file(dir.path(), "qwen3:0.6b");
    let mut args = valid_args("/nonexistent/reference.json", "127.0.0.1:0");
    args.extend(
        [
            "--owner-key-from-client",
            "--model-key",
            "/nonexistent/model.key",
            "--key-policy",
            policy.to_str().unwrap(),
        ]
        .map(String::from),
    );
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, err) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains("--owner-key-from-client and --model-key exclude each other"),
        "{err}"
    );
    assert!(out.is_empty(), "{out}");
    assert!(!dir.path().join("run").exists() && !dir.path().join("state").exists());
}

/// `--owner-key-from-client` needs the owner's policy (`--key-policy`),
/// which names the sealed weights the config asks the TD for: without it, a
/// usage error (2) before anything runs. A file that is no policy, or a
/// policy for another model, is the relay's 102 before its config: nothing
/// would be created. With the policy, the config names the sealed weights.
/// The mode's fixed `--listen` port: nothing binds it here.
#[cfg(debug_assertions)]
#[test]
fn the_flag_needs_a_sealed_config() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let with = |extra: &[&str]| {
        let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:8478");
        args.extend(extra.iter().map(|s| s.to_string()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        run(&args, Stdio::null(), dir.path())
    };
    let (code, out, err) = with(&["--owner-key-from-client"]);
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains("--owner-key-from-client needs --key-policy"),
        "{err}"
    );
    assert!(out.is_empty(), "{out}");

    let not_a_policy = dir.path().join("not-a-policy.json");
    std::fs::write(&not_a_policy, b"{}").unwrap();
    let other = policy_file(dir.path(), "qwen3:1.7b");
    for (file, says) in [
        (&not_a_policy, "key policy: "),
        (
            &other,
            "the model key policy is for base model \"qwen3:1.7b\"",
        ),
    ] {
        let (code, out, err) = with(&[
            "--owner-key-from-client",
            "--key-policy",
            file.to_str().unwrap(),
        ]);
        assert_eq!(code, 102, "{err}\n{out}");
        let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
        assert_eq!(event["event"], "refused", "{event}");
        assert_eq!(event["code"], 102, "{event}");
        assert!(event["reason"].as_str().unwrap().contains(says), "{event}");
        assert!(!out.contains("\"config\""), "no config is announced: {out}");
    }

    let policy = policy_file(dir.path(), "qwen3:0.6b");
    let (code, out, err) = with(&[
        "--owner-key-from-client",
        "--key-policy",
        policy.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "stdin closed after the config: {err}");
    let config: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(config["event"], "config", "{config}");
    let bytes = {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .decode(config["config_b64"].as_str().unwrap())
            .unwrap()
    };
    let loaded = x0ne_infer::cloud_config::parse(&bytes).expect("a valid config");
    let sealed = loaded
        .config
        .sealed
        .expect("the config names sealed weights");
    assert_eq!(sealed.sealed_sha256, "33".repeat(32));
}

/// `--attest cpu` is refused by name before anything runs: the TD serves only
/// on its attested GPU, so the relay never asks for a CPU-only proof.
#[test]
fn attest_cpu_is_refused_by_name_before_anything_runs() {
    let dir = tempfile::tempdir().unwrap();
    for (value, says) in [
        ("cpu", "--attest cpu: refused"),
        ("gpu", "unknown --attest value"),
    ] {
        let mut args = valid_args("/nonexistent/reference.json", "127.0.0.1:0");
        args.extend(["--attest".to_string(), value.to_string()]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, out, err) = run(&args, Stdio::null(), dir.path());
        assert_eq!(code, 2, "{value}: {err}");
        assert!(err.contains(says), "{value}: {err}");
        assert!(out.is_empty(), "{out}");
    }
    assert!(!dir.path().join("run").exists() && !dir.path().join("state").exists());
}

/// SECURITY: the TCB policy flags tighten the build's floor and never
/// loosen it. A looser or unreadable value is a usage error (2) before
/// anything runs; `--help` names both flags.
#[test]
fn the_tcb_policy_flags_tighten_and_a_looser_value_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    for (args, says) in [
        (
            ["--min-tcb-evaluation", "21"],
            "minimum TCB evaluation 21 is below this build's 22",
        ),
        (
            ["--max-collateral-age", "86401"],
            "maximum collateral age 86401 s is above this build's 86400 s",
        ),
        (["--min-tcb-evaluation", "latest"], "--min-tcb-evaluation"),
        (["--max-collateral-age", "-1"], "--max-collateral-age"),
        (["--tcb-policy", "lenient"], "--tcb-policy"),
    ] {
        let mut argv = vec!["--protocol", "1"];
        argv.extend(args);
        let (code, out, err) = run(&argv, Stdio::null(), dir.path());
        assert_eq!(code, 2, "{args:?}: {err}");
        assert!(err.contains(says), "{args:?}: {err}");
        assert!(out.is_empty(), "{args:?}: {out}");
    }
    // A refusal floor beside the mode that only names: refused, not ignored.
    let (code, out, err) = run(
        &[
            "--protocol",
            "1",
            "--tcb-policy",
            "transparent",
            "--min-tcb-evaluation",
            "23",
        ],
        Stdio::null(),
        dir.path(),
    );
    assert_eq!(code, 2, "{err}");
    assert!(
        err.contains("--min-tcb-evaluation refuses only under --tcb-policy strict"),
        "{err}"
    );
    assert!(out.is_empty(), "{out}");
    assert!(!dir.path().join("run").exists() && !dir.path().join("state").exists());
    let (_, out, _) = run(&["--help"], Stdio::null(), dir.path());
    assert!(
        out.contains("--min-tcb-evaluation <N>")
            && out.contains("--max-collateral-age <secs>")
            && out.contains("--tcb-policy <mode>"),
        "{out}"
    );
}

/// SECURITY: the policy the flags build is the one the relay applies: its
/// config names it (`up` refuses a looser one), the build's floor without
/// flags. A relay that parsed the flags and kept the production policy
/// fails here.
#[cfg(debug_assertions)]
#[test]
fn the_relay_config_names_the_tcb_policy_its_flags_set() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    for (flags, want) in [
        (&[][..], ("transparent", 22, 86_400)),
        (&["--tcb-policy", "strict"][..], ("strict", 22, 86_400)),
        (
            &["--tcb-policy", "transparent"][..],
            ("transparent", 22, 86_400),
        ),
        // A floor alone keeps its meaning of 2026-10-27: refuse below it.
        (&["--min-tcb-evaluation", "23"][..], ("strict", 23, 86_400)),
        (
            &["--max-collateral-age", "3600"][..],
            ("transparent", 22, 3600),
        ),
        (
            &[
                "--tcb-policy",
                "strict",
                "--min-tcb-evaluation",
                "24",
                "--max-collateral-age",
                "60",
            ][..],
            ("strict", 24, 60),
        ),
    ] {
        let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
        args.extend(flags.iter().map(|s| s.to_string()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, out, err) = run(&args, Stdio::null(), dir.path());
        assert_eq!(code, 2, "{flags:?}: {out}{err}");
        let config: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
        assert_eq!(config["event"], "config", "{config}");
        assert_eq!(
            config["tcb_policy"],
            serde_json::json!({"mode": want.0, "min_tcb_evaluation": want.1, "max_collateral_age_secs": want.2}),
            "{flags:?}: {config}"
        );
    }
}

/// Stricter values pass the usage check: the relay goes on to the image
/// reference (here unusable, 89), the policy taken.
#[cfg(debug_assertions)]
#[test]
fn stricter_tcb_policy_flags_are_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let mut args = valid_args("/nonexistent/x0ne-cvm.json", "127.0.0.1:0");
    args.extend(["--min-tcb-evaluation", "23", "--max-collateral-age", "3600"].map(String::from));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, err) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 89, "{out}{err}");
}

#[cfg(debug_assertions)]
#[test]
fn an_unusable_reference_is_refused_with_89_in_the_protocol() {
    let dir = tempfile::tempdir().unwrap();
    let args = valid_args("/nonexistent/x0ne-cvm.json", "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 89, "{out}");
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(event["v"], 1);
    assert_eq!(event["event"], "refused");
    assert_eq!(event["code"], 89);
    assert!(
        event["reason"]
            .as_str()
            .unwrap()
            .contains("image reference"),
        "{event}"
    );
}

/// A v1 reference, written before RTMR1 pinned the disk's GPT, is refused
/// with 89 and named, rather than read with the old RTMR1 policy.
#[cfg(debug_assertions)]
#[test]
fn a_v1_reference_is_refused_with_89_and_named() {
    let dir = tempfile::tempdir().unwrap();
    let path = reference_file(dir.path());
    let mut body: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    body["schema"] = "x0ne-engine/reference/v1".into();
    body["rtmr1"]
        .as_object_mut()
        .unwrap()
        .remove("gpt_event_sha384");
    // Signed and logged again: the TEST key and log pass, so 89 is the
    // schema's refusal.
    let bytes = serde_json::to_vec_pretty(&body).unwrap();
    let sig = x0ne_infer::archive_key::test_key::sign(&bytes, now() as u32 - 60);
    std::fs::write(&path, &bytes).unwrap();
    std::fs::write(x0ne_infer::reference::signature_path(&path), sig).unwrap();
    x0ne_infer::transparency::test_log::log_reference(&path, now() - 60).unwrap();
    let args = valid_args(path.to_str().unwrap(), "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 89, "{out}");
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    let reason = event["reason"].as_str().unwrap();
    assert!(
        reason.contains("x0ne-engine/reference/v1") && reason.contains("GPT"),
        "{event}"
    );
}

/// A reference that reports RTMR0 instead of pinning it (`rtmr0.policy`
/// `report`, every x0ne-cvm 0.2.x reference published before 2026-10-31)
/// is signed and logged, then refused with 104 and named, before the relay
/// listens: nothing is created.
#[cfg(debug_assertions)]
#[test]
fn a_reference_reporting_rtmr0_is_refused_with_104_and_named() {
    let dir = tempfile::tempdir().unwrap();
    let path = reference_file_with(
        dir.path(),
        serde_json::json!({"policy": "report", "known": {"a3-highgpu-1g": []}}),
    );
    let args = valid_args(path.to_str().unwrap(), "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 104, "{out}");
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(event["event"], "refused", "{event}");
    let reason = event["reason"].as_str().unwrap();
    assert!(
        reason.contains("RTMR0")
            && reason.contains("\"report\"")
            && reason.contains("gce-endorsed"),
        "{event}"
    );
}

#[cfg(debug_assertions)]
#[test]
fn a_listen_address_off_the_loopback_is_refused_before_the_config() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let args = valid_args(reference.to_str().unwrap(), "0.0.0.0:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 2, "{out}");
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(event["event"], "refused", "{event}");
    assert!(
        event["reason"].as_str().unwrap().contains("loopback"),
        "{event}"
    );
    assert!(!out.contains("\"config\""), "no config is announced: {out}");
}

#[cfg(debug_assertions)]
#[test]
fn a_closed_control_stream_after_the_config_stops_the_relay_with_2() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 2, "{out}");
    let mut lines = out.lines();
    let config: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert_eq!(config["event"], "config", "{config}");
    assert_eq!(config["config_sha256"].as_str().unwrap().len(), 64);
    // The image of the reference it verified: `up` refuses another.
    assert_eq!(
        config["image"],
        serde_json::json!({"gcp_image": "x0ne-cvm-0-1-0", "disk_tar_sha256": "0".repeat(64)}),
        "{config}"
    );
    let bytes = {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .decode(config["config_b64"].as_str().unwrap())
            .unwrap()
    };
    let loaded = x0ne_infer::cloud_config::parse(&bytes).expect("a valid config");
    assert_eq!(loaded.config.model, "qwen3:0.6b");
    assert_eq!(loaded.config.attest, "cpu+gpu");
    assert_eq!(loaded.config.listen_port, 443);
    assert!(lines.next().is_none(), "nothing after the config: {out}");
    assert!(
        !dir.path().join("run/x0ne-engine/local.key").exists(),
        "no key file before a verdict"
    );
}

/// SECURITY: a reference signed by the TEST archive key but absent
/// from the TEST transparency log: exit 100 before a config exists.
#[cfg(debug_assertions)]
#[test]
fn a_reference_absent_from_the_log_is_refused_with_100() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let _ = std::fs::remove_file(x0ne_infer::transparency::proof_path(&reference));
    let args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 100, "{out}");
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(event["event"], "refused", "{event}");
    assert_eq!(event["code"], 100, "{event}");
    assert!(!out.contains("\"config\""), "no config is announced: {out}");
}

/// [`reference_file`], its proof cosigned at `at` by the TEST witness, in a
/// TEST log of its own next to it (`tlog/`, the log the TEST pin reads).
#[cfg(debug_assertions)]
fn reference_file_cosigned_at(dir: &std::path::Path, at: u64) -> std::path::PathBuf {
    let path = reference_file(dir);
    std::fs::remove_dir_all(dir.join("tlog")).unwrap();
    x0ne_infer::transparency::test_log::log_reference(&path, at).unwrap();
    path
}

/// The reference's proof moved to `<dir>/proofs/`, as a timer renews it
/// away from the reference: its new path.
#[cfg(debug_assertions)]
fn proof_moved_away(reference: &std::path::Path, dir: &std::path::Path) -> std::path::PathBuf {
    let away = dir.join("proofs").join("x0ne-cvm-0.1.0.json.tlog-proof");
    std::fs::create_dir_all(away.parent().unwrap()).unwrap();
    std::fs::rename(x0ne_infer::transparency::proof_path(reference), &away).unwrap();
    away
}

/// The first line of `out` as the relay's `refused` event: its code and reason.
#[cfg(debug_assertions)]
fn refusal(out: &str) -> (i64, String) {
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(event["event"], "refused", "{event}");
    (
        event["code"].as_i64().unwrap(),
        event["reason"].as_str().unwrap().to_string(),
    )
}

/// `--tlog-proof <file>`: the relay reads the reference's proof there, not
/// next to the reference, and goes on to its config; without the flag it
/// reads the file next to the reference, as before, and refuses (100)
/// naming it. A link named by the flag is refused (100), naming it.
#[cfg(debug_assertions)]
#[test]
fn the_relay_reads_its_proof_where_tlog_proof_names_it() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let beside = x0ne_infer::transparency::proof_path(&reference);
    let away = proof_moved_away(&reference, dir.path());
    let args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
    let with = |flag: &[&str]| {
        let mut a: Vec<&str> = args.iter().map(String::as_str).collect();
        a.extend_from_slice(flag);
        run(&a, Stdio::null(), dir.path())
    };
    let (code, out, _) = with(&[]);
    assert_eq!(code, 100, "{out}");
    let (_, reason) = refusal(&out);
    assert!(
        reason.contains("no proof of inclusion") && reason.contains(beside.to_str().unwrap()),
        "{reason}"
    );
    let (code, out, err) = with(&["--tlog-proof", away.to_str().unwrap()]);
    assert_eq!(
        code, 2,
        "the control stream closed after the config: {out}{err}"
    );
    let config: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(config["event"], "config", "{config}");
    let link = dir.path().join("proofs").join("link.tlog-proof");
    std::os::unix::fs::symlink(&away, &link).unwrap();
    let (code, out, _) = with(&["--tlog-proof", link.to_str().unwrap()]);
    assert_eq!(code, 100, "{out}");
    let (_, reason) = refusal(&out);
    assert!(
        reason.contains(link.to_str().unwrap()) && reason.contains("not a regular file"),
        "{reason}"
    );
    assert!(!out.contains("\"config\""), "no config is announced: {out}");
}

/// `check-reference`'s one line on standard output, and the value of its
/// `expires_at=`.
#[cfg(debug_assertions)]
fn checked(out: &str) -> (String, Option<u64>) {
    assert_eq!(out.lines().count(), 1, "one line: {out:?}");
    let line = out.trim_end().to_string();
    let expires = line.split_whitespace().find_map(|w| {
        w.strip_prefix("expires_at=")
            .map(|n| n.parse::<u64>().expect("expires_at=<unix>"))
    });
    (line, expires)
}

/// `check-reference`: a session's checks of its reference before anything
/// is created (pins, signature, log, image), with no session. A valid
/// reference: 0 and one line that says when its proof stops being accepted,
/// `expires_at=<unix>` (the TEST witness's cosignature plus the TEST
/// maximum age) and the same second in UTC; `--tlog-proof` reads the proof
/// where it lies. Nothing is opened, no key file is written.
#[cfg(debug_assertions)]
#[test]
fn check_reference_accepts_a_valid_reference_and_prints_its_expiry() {
    let dir = tempfile::tempdir().unwrap();
    let at = now() - 60;
    let reference = reference_file_cosigned_at(dir.path(), at);
    let r = reference.to_str().unwrap();
    let expires = at + x0ne_infer::transparency::test_log::MAX_AGE_S;
    let utc = format!(
        "{}T{:02}:{:02}:{:02}Z",
        x0ne_infer::openpgp::utc_date(expires),
        expires % 86_400 / 3600,
        expires % 3600 / 60,
        expires % 60
    );
    for offline in [false, true] {
        let mut args = vec!["check-reference", "--reference", r];
        if offline {
            args.push("--offline");
        }
        let (code, out, err) = run(&args, Stdio::null(), dir.path());
        assert_eq!(code, 0, "{out}{err}");
        assert!(err.is_empty(), "{err}");
        let (line, at_unix) = checked(&out);
        assert_eq!(at_unix, Some(expires), "{line}");
        assert!(line.contains(&format!("({utc})")), "{utc}: {line}");
        assert!(line.contains(r), "names the reference: {line}");
        assert!(
            line.contains(
                x0ne_infer::transparency::proof_path(&reference)
                    .to_str()
                    .unwrap()
            ),
            "names the proof: {line}"
        );
    }
    let away = proof_moved_away(&reference, dir.path());
    let (code, out, _) = run(
        &[
            "check-reference",
            "--reference",
            r,
            "--tlog-proof",
            away.to_str().unwrap(),
        ],
        Stdio::null(),
        dir.path(),
    );
    assert_eq!(code, 0, "{out}");
    let (line, at_unix) = checked(&out);
    assert_eq!(at_unix, Some(expires), "{line}");
    assert!(line.contains(away.to_str().unwrap()), "{line}");
    assert!(
        !dir.path().join("run").exists(),
        "no runtime directory, no key file"
    );
}

/// The line is one line whatever the paths
/// hold. A proof whose file name carries a newline and `expires_at=0` was
/// printed raw: two lines, and a second date for a probe to read. The
/// paths are printed escaped, the date first; a refusal naming such a file
/// is one line too.
#[cfg(debug_assertions)]
#[test]
fn check_reference_prints_one_line_whatever_the_paths_hold() {
    let dir = tempfile::tempdir().unwrap();
    let at = now() - 60;
    let reference = reference_file_cosigned_at(dir.path(), at);
    let r = reference.to_str().unwrap();
    let odd = dir.path().join("proof\nexpires_at=0");
    std::fs::rename(x0ne_infer::transparency::proof_path(&reference), &odd).unwrap();
    let args = |proof: &std::path::Path| {
        let mut a = vec![
            "check-reference".to_string(),
            "--reference".into(),
            r.into(),
        ];
        a.extend(["--tlog-proof".into(), proof.to_str().unwrap().into()]);
        a.push("--offline".into());
        a
    };
    let a = args(&odd);
    let (code, out, err) = run(
        &a.iter().map(String::as_str).collect::<Vec<_>>(),
        Stdio::null(),
        dir.path(),
    );
    assert_eq!(code, 0, "{out}{err}");
    let (line, at_unix) = checked(&out);
    let expires = at + x0ne_infer::transparency::test_log::MAX_AGE_S;
    assert_eq!(at_unix, Some(expires), "{line}");
    assert!(
        line.starts_with(&format!(
            "x0ne-engine-proxy check-reference: accepted expires_at={expires} ("
        )),
        "{line}"
    );
    assert!(line.contains("proof\\nexpires_at=0"), "escaped: {line}");
    let a = args(&dir.path().join("missing\nexpires_at=0"));
    let (code, out, _) = run(
        &a.iter().map(String::as_str).collect::<Vec<_>>(),
        Stdio::null(),
        dir.path(),
    );
    assert_eq!(code, 100, "{out}");
    let (line, at_unix) = checked(&out);
    assert_eq!(at_unix, None, "{line}");
    assert!(
        line.starts_with("x0ne-engine-proxy check-reference: refused (100): ")
            && line.contains("missing\\nexpires_at=0"),
        "{line}"
    );
}

/// `check-reference` refuses as a session would, with its exit, on one
/// line that names the refusal and carries no `expires_at=`: a proof past
/// the TEST maximum age (100, the TEST log next to it holding no fresher
/// checkpoint; offline too, saying the log was not read), a reference
/// signature that does not verify (99), a checkpoint whose log signature
/// does not verify (100), no proof (100, naming the file looked for), a
/// link named as the proof (100). A usage error is 2.
#[cfg(debug_assertions)]
#[test]
fn check_reference_refuses_as_a_session_would() {
    let check = |dir: &std::path::Path, args: &[&str]| {
        let mut a = vec!["check-reference"];
        a.extend_from_slice(args);
        let (code, out, err) = run(&a, Stdio::null(), dir);
        assert!(err.is_empty(), "{err}");
        let (line, expires) = checked(&out);
        assert_eq!(expires, None, "{line}");
        (code, line)
    };
    // Expired: cosigned an hour before the TEST maximum age.
    let dir = tempfile::tempdir().unwrap();
    let old = now() - x0ne_infer::transparency::test_log::MAX_AGE_S - 3600;
    let reference = reference_file_cosigned_at(dir.path(), old);
    let r = reference.to_str().unwrap();
    let (code, line) = check(dir.path(), &["--reference", r]);
    assert_eq!(code, 100, "{line}");
    assert!(
        line.contains("refused (100)") && line.contains("stale"),
        "{line}"
    );
    let (code, line) = check(dir.path(), &["--reference", r, "--offline"]);
    assert_eq!(code, 100, "{line}");
    assert!(line.contains("offline"), "{line}");
    // A false reference signature: the .sig of other bytes.
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let r = reference.to_str().unwrap();
    let sig = x0ne_infer::archive_key::test_key::sign(b"other bytes", now() as u32 - 60);
    std::fs::write(x0ne_infer::reference::signature_path(&reference), sig).unwrap();
    let (code, line) = check(dir.path(), &["--reference", r]);
    assert_eq!(code, 99, "{line}");
    assert!(
        line.contains("not signed by the x0ne archive key"),
        "{line}"
    );
    // A false log signature on the proof's checkpoint.
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let r = reference.to_str().unwrap();
    let proof_file = x0ne_infer::transparency::proof_path(&reference);
    let proof = std::fs::read_to_string(&proof_file).unwrap();
    let origin = x0ne_infer::transparency::test_log::ORIGIN;
    let line_of_log = proof
        .lines()
        .find(|l| l.starts_with(&format!("\u{2014} {origin} ")))
        .unwrap();
    let (head, sig) = line_of_log.rsplit_once(' ').unwrap();
    let mut raw = {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .decode(sig)
            .unwrap()
    };
    let last = raw.len() - 1;
    raw[last] ^= 1;
    let forged = {
        use base64::Engine as _;
        format!(
            "{head} {}",
            base64::engine::general_purpose::STANDARD.encode(&raw)
        )
    };
    std::fs::write(&proof_file, proof.replacen(line_of_log, &forged, 1)).unwrap();
    let (code, line) = check(dir.path(), &["--reference", r]);
    assert_eq!(code, 100, "{line}");
    assert!(line.contains(proof_file.to_str().unwrap()), "{line}");
    // No proof: the file looked for is named, next to it or as given.
    std::fs::remove_file(&proof_file).unwrap();
    let (code, line) = check(dir.path(), &["--reference", r]);
    assert_eq!(code, 100, "{line}");
    assert!(
        line.contains("no proof of inclusion") && line.contains(proof_file.to_str().unwrap()),
        "{line}"
    );
    let missing = dir.path().join("absent.tlog-proof");
    let (code, line) = check(
        dir.path(),
        &["--reference", r, "--tlog-proof", missing.to_str().unwrap()],
    );
    assert_eq!(code, 100, "{line}");
    assert!(line.contains(missing.to_str().unwrap()), "{line}");
    // A link named as the proof.
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let r = reference.to_str().unwrap();
    let away = proof_moved_away(&reference, dir.path());
    let link = dir.path().join("link.tlog-proof");
    std::os::unix::fs::symlink(&away, &link).unwrap();
    let (code, line) = check(
        dir.path(),
        &["--reference", r, "--tlog-proof", link.to_str().unwrap()],
    );
    assert_eq!(code, 100, "{line}");
    assert!(
        line.contains(link.to_str().unwrap()) && line.contains("not a regular file"),
        "{line}"
    );
    // Usage.
    for bad in [&["--bogus"][..], &["--tlog-proof"], &["--reference"]] {
        let mut a = vec!["check-reference"];
        a.extend_from_slice(bad);
        let (code, out, err) = run(&a, Stdio::null(), dir.path());
        assert_eq!(code, 2, "{bad:?}: {out}{err}");
    }
}

/// A state directory that is not this user's alone is refused, 109, by
/// `check-reference` and by a session, naming it and writing nothing in it:
/// one others can write in, and none at all (neither XDG_STATE_HOME nor
/// HOME, where a directory of the temp dir, shared with every user, was
/// used).
#[cfg(debug_assertions)]
#[test]
fn a_state_directory_not_its_own_is_refused_before_a_session() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let r = reference.to_str().unwrap();
    let st = dir.path().join("state").join("x0ne-engine");
    std::fs::create_dir_all(&st).unwrap();
    std::fs::set_permissions(&st, std::fs::Permissions::from_mode(0o777)).unwrap();
    let (code, out, err) = run(
        &["check-reference", "--reference", r],
        Stdio::null(),
        dir.path(),
    );
    assert!(err.is_empty(), "{err}");
    let (line, expires) = checked(&out);
    assert_eq!((code, expires), (109, None), "{line}");
    assert!(
        line.contains("refused (109)")
            && line.contains("tlog state refused")
            && line.contains(&format!("{}: writable", st.display())),
        "{line}"
    );
    let args = valid_args(r, "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 109, "{out}");
    let (event, reason) = refusal(&out);
    assert_eq!(event, 109, "{reason}");
    assert!(reason.contains(&st.display().to_string()), "{reason}");
    assert_eq!(
        std::fs::read_dir(&st).unwrap().count(),
        0,
        "nothing written"
    );
    // No state directory at all.
    let o = Command::new(BIN)
        .args(["check-reference", "--reference", r])
        .env_clear()
        .env("XDG_RUNTIME_DIR", dir.path().join("run"))
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    assert_eq!(o.status.code(), Some(109), "{out}");
    assert!(
        out.contains("refused (109)") && out.contains("neither XDG_STATE_HOME nor HOME"),
        "{out}"
    );
}

/// A state of the log this machine cannot use, here one that is not a
/// checkpoint, is refused by `check-reference` as the state's, 109, never
/// as the log's, 100: the line names the state and says what to do, and
/// the file is left as found.
#[cfg(debug_assertions)]
#[test]
fn a_state_that_is_not_a_checkpoint_is_refused_as_the_states() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let r = reference.to_str().unwrap();
    let args = ["check-reference", "--reference", r];
    let (code, out, err) = run(&args, Stdio::null(), dir.path());
    assert_eq!(code, 0, "{out}{err}");
    let file = x0ne_infer::transparency::state_file(
        &dir.path().join("state").join("x0ne-engine"),
        x0ne_infer::transparency::test_log::ORIGIN,
    );
    std::fs::write(&file, "not a checkpoint\n").unwrap();
    let (code, out, err) = run(&args, Stdio::null(), dir.path());
    assert!(err.is_empty(), "{err}");
    let (line, expires) = checked(&out);
    assert_eq!((code, expires), (109, None), "{line}");
    assert!(
        line.contains("refused (109)")
            && line.contains("tlog state refused")
            && line.contains(file.to_str().unwrap()),
        "{line}"
    );
    assert_eq!(std::fs::read(&file).unwrap(), b"not a checkpoint\n");
}

/// Alone, the relay prints its progress and its refusal on stderr; with
/// `--quiet`, as `x0ne-engine cloud` starts it, stderr stays empty and
/// stdout carries the same events. A boot deadline in the past: 88 before
/// any connection.
#[cfg(debug_assertions)]
#[test]
fn quiet_leaves_the_progress_and_the_refusal_to_the_protocol() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let connect = dir.path().join("connect.jsonl");
    std::fs::write(
        &connect,
        "{\"v\":1,\"cmd\":\"connect\",\"endpoint\":\"127.0.0.1:9\",\"boot_deadline_unix\":1}\n",
    )
    .unwrap();
    for quiet in [false, true] {
        let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
        if quiet {
            args.push("--quiet".into());
        }
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let stdin = Stdio::from(std::fs::File::open(&connect).unwrap());
        let (code, out, err) = run(&args, stdin, dir.path());
        assert_eq!(code, 88, "quiet {quiet}: {err}");
        let events: Vec<serde_json::Value> = out
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let names: Vec<&str> = events
            .iter()
            .map(|e| e["event"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["config", "progress", "refused"], "{out}");
        assert_eq!(events[1]["stage"], "connecting");
        assert_eq!(events[2]["code"], 88);
        if quiet {
            assert_eq!(err, "", "quiet");
        } else {
            assert_eq!(
                err.lines().collect::<Vec<_>>(),
                [
                    format!(
                        "x0ne-engine-proxy: connecting: {}",
                        events[1]["detail"].as_str().unwrap()
                    ),
                    format!(
                        "x0ne-engine-proxy: REFUSED (88): {}",
                        events[2]["reason"].as_str().unwrap()
                    ),
                ],
                "{err}"
            );
        }
    }
}

/// `--quiet` mutes only what is also an event: a bad control line and a
/// second connect are not events, so they stay on stderr.
#[cfg(debug_assertions)]
#[test]
fn quiet_keeps_the_control_stream_messages_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let connect = format!(
        "{{\"v\":1,\"cmd\":\"connect\",\"endpoint\":\"127.0.0.1:9\",\"boot_deadline_unix\":{}}}\n",
        now() + 60
    );
    let input = dir.path().join("control.jsonl");
    std::fs::write(
        &input,
        format!("nope\n{connect}{connect}{{\"v\":1,\"cmd\":\"stop\"}}\n"),
    )
    .unwrap();
    let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
    args.push("--quiet".into());
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let stdin = Stdio::from(std::fs::File::open(&input).unwrap());
    let (code, out, err) = run(&args, stdin, dir.path());
    assert_eq!(code, 0, "{err}");
    let names: Vec<String> = out
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["event"].to_string())
        .collect();
    assert_eq!(
        names,
        ["\"config\"", "\"progress\"", "\"stopped\""],
        "{out}"
    );
    let lines: Vec<&str> = err.lines().collect();
    assert_eq!(lines.len(), 2, "{err}");
    assert!(
        lines[0].starts_with("x0ne-engine-proxy: control: not JSON: ")
            && lines[0].ends_with(", ignored"),
        "{err}"
    );
    assert_eq!(
        lines[1], "x0ne-engine-proxy: control: a second connect, ignored",
        "{err}"
    );
}

/// Colors on stderr only, never in the protocol on stdout; `NO_COLOR` wins
/// over `CLICOLOR_FORCE`. Pipes here, so color only when forced.
#[cfg(debug_assertions)]
#[test]
fn refusals_are_red_on_stderr_when_forced_and_the_protocol_never_is() {
    let dir = tempfile::tempdir().unwrap();
    let args = valid_args("/nonexistent/x0ne-cvm.json", "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let forced = [("CLICOLOR_FORCE", "1")];
    let (code, out, err) = run_with(&args, Stdio::null(), dir.path(), &forced);
    assert_eq!(code, 89, "{err}");
    assert!(
        err.starts_with("\x1b[31mx0ne-engine-proxy: image reference: ")
            && err.ends_with("\x1b[0m\n"),
        "{err:?}"
    );
    assert!(!out.contains('\x1b'), "{out:?}");
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    assert_eq!(event["event"], "refused");
    assert!(!event["reason"].as_str().unwrap().contains('\x1b'));

    let key = dir.path().join("missing.key");
    let chat = [
        "chat",
        "--listen",
        "127.0.0.1:9",
        "--key-file",
        key.to_str().unwrap(),
    ];
    let (code, _, err) = run_with(&chat, Stdio::null(), dir.path(), &forced);
    assert_eq!(code, 1, "{err}");
    assert!(
        err.starts_with("\x1b[31mx0ne-engine-proxy chat: "),
        "{err:?}"
    );

    for vars in [
        &[("NO_COLOR", "1"), ("CLICOLOR_FORCE", "1")][..],
        &[("TERM", "xterm-256color")][..],
    ] {
        let (code, out, err) = run_with(&args, Stdio::null(), dir.path(), vars);
        assert_eq!(code, 89, "{vars:?}");
        assert!(
            !err.contains('\x1b') && !out.contains('\x1b'),
            "{vars:?}: {err:?}"
        );
        let (code, _, err) = run_with(&chat, Stdio::null(), dir.path(), vars);
        assert_eq!(code, 1, "{vars:?}");
        assert!(
            err.starts_with("x0ne-engine-proxy chat: "),
            "{vars:?}: {err:?}"
        );
    }
}

#[cfg(debug_assertions)]
fn refused_99(reference: &std::path::Path, dir: &std::path::Path, why: &str) {
    let args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir);
    assert_eq!(code, 99, "{why}: {out}");
    let mut lines = out.lines();
    let event: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert_eq!(event["event"], "refused", "{why}: {event}");
    assert_eq!(event["code"], 99, "{why}: {event}");
    let reason = event["reason"].as_str().unwrap();
    assert!(
        reason.contains("not signed by the x0ne archive key"),
        "{why}: {reason}"
    );
    assert!(
        lines.next().is_none(),
        "{why}: no config is announced: {out}"
    );
    assert!(!dir.join("run").exists(), "{why}: nothing written");
}

/// SECURITY: unsigned, signed by another key, or changed after signing:
/// exit 99 before a config exists, so `cloud up` creates nothing.
#[cfg(debug_assertions)]
#[test]
fn a_reference_not_signed_by_the_pinned_key_is_refused_with_99() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let sig = x0ne_infer::reference::signature_path(&reference);
    std::fs::remove_file(&sig).unwrap();
    refused_99(&reference, dir.path(), "no .sig");

    let reference = reference_file(dir.path());
    let mut bytes = std::fs::read(&reference).unwrap();
    let at = bytes.iter().position(|&b| b == b'0').unwrap();
    bytes[at] = b'1';
    std::fs::write(&reference, bytes).unwrap();
    refused_99(&reference, dir.path(), "one byte changed after signing");

    // Signed by GnuPG with another TEST key (tests/archive_key/).
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/archive_key");
    let other = dir.path().join("other.json");
    std::fs::copy(fixtures.join("reference.json"), &other).unwrap();
    std::fs::copy(
        fixtures.join("reference.json.sig"),
        dir.path().join("other.json.sig"),
    )
    .unwrap();
    refused_99(&other, dir.path(), "another key");
}

/// SECURITY: `cargo test --release` and the release `cloud_probe` carry
/// `test-archive-key` too (self dev-dependency). Without debug assertions
/// the relay pins `RELEASE`: a reference signed by the TEST key is refused,
/// with 99 before the signing ceremony and once both pins are in, and with
/// 100 between the two, when the archive key is pinned and the log not yet:
/// the relay asks for both pins before it reads a signature. A release
/// build that pinned the TEST key would pin the TEST log too and admit it.
#[cfg(not(debug_assertions))]
#[test]
fn a_release_build_never_pins_the_test_key() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, _) = run(&args, Stdio::null(), dir.path());
    let (want_code, want) = match (
        x0ne_infer::archive_key::RELEASE.is_some(),
        x0ne_infer::transparency::RELEASE.is_some(),
    ) {
        (false, _) => (99, "built before the signing ceremony"),
        (true, false) => (100, "this build pins no transparency log"),
        (true, true) => (99, "not signed by the x0ne archive key"),
    };
    assert_eq!(code, want_code, "{out}");
    let mut lines = out.lines();
    let event: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert_eq!(event["event"], "refused", "{event}");
    assert_eq!(event["code"], want_code, "{event}");
    let reason = event["reason"].as_str().unwrap();
    assert!(reason.contains(want), "{reason}");
    assert!(!reason.contains("TEST"), "{reason}");
    assert!(lines.next().is_none(), "no config is announced: {out}");
    assert!(!dir.path().join("run").exists(), "nothing written");
}

/// SECURITY: `check-reference` in a release build refuses the reference
/// the TEST key signed as a session of that build does
/// (`a_release_build_never_pins_the_test_key`): the same code, one line,
/// no `expires_at=`.
#[cfg(not(debug_assertions))]
#[test]
fn check_reference_in_a_release_build_never_admits_the_test_key() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let (code, out, _) = run(
        &[
            "check-reference",
            "--reference",
            reference.to_str().unwrap(),
            "--offline",
        ],
        Stdio::null(),
        dir.path(),
    );
    let (want_code, want) = match (
        x0ne_infer::archive_key::RELEASE.is_some(),
        x0ne_infer::transparency::RELEASE.is_some(),
    ) {
        (false, _) => (99, "built before the signing ceremony"),
        (true, false) => (100, "this build pins no transparency log"),
        (true, true) => (99, "not signed by the x0ne archive key"),
    };
    assert_eq!(code, want_code, "{out}");
    assert_eq!(out.lines().count(), 1, "{out}");
    assert!(
        out.contains(&format!("refused ({want_code})")) && out.contains(want),
        "{out}"
    );
    assert!(!out.contains("expires_at="), "{out}");
}

/// `pins`: the anchors this build pins, asked by the lifecycle before the
/// token. A debug test build pins the TEST key and the TEST log, which anyone
/// can sign with, and says so (`"test": true`): the lifecycle refuses such a
/// relay. `pins` writes nothing and takes no argument.
#[cfg(debug_assertions)]
#[test]
fn pins_names_the_test_anchors_of_a_debug_build() {
    let dir = tempfile::tempdir().unwrap();
    let (code, out, err) = run(&["pins"], Stdio::null(), dir.path());
    assert_eq!(code, 0, "{out}{err}");
    let fpr = x0ne_infer::openpgp::Cert::parse(&x0ne_infer::archive_key::test_key::keyring())
        .unwrap()
        .primary_fingerprint();
    let origin = x0ne_infer::transparency::test_log::policy().origin;
    let event: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        event,
        serde_json::json!({"v": 1, "event": "pins", "archive_key": fpr, "transparency_log": origin, "test": true})
    );
    assert_eq!(out.lines().count(), 1, "{out}");
    assert!(err.is_empty(), "{err}");
    assert!(!dir.path().join("run").exists() && !dir.path().join("state").exists());
    let (code, _, err) = run(&["pins", "--quiet"], Stdio::null(), dir.path());
    assert_eq!(code, 2, "{err}");
}

/// In a release build `pins` refuses as a session would: 99 without the
/// archive key, 100 without the transparency log.
#[cfg(not(debug_assertions))]
#[test]
fn pins_refuses_as_a_session_would_in_a_release_build() {
    let dir = tempfile::tempdir().unwrap();
    let (code, out, _) = run(&["pins"], Stdio::null(), dir.path());
    let event: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    let want = match (
        x0ne_infer::archive_key::RELEASE.is_some(),
        x0ne_infer::transparency::RELEASE.is_some(),
    ) {
        (false, _) => Some((99, "pins no x0ne archive key")),
        (true, false) => Some((100, "pins no transparency log")),
        (true, true) => None,
    };
    match want {
        Some((c, why)) => {
            assert_eq!(code, c, "{out}");
            assert_eq!(event["event"], "refused", "{event}");
            assert_eq!(event["code"], c, "{event}");
            assert!(event["reason"].as_str().unwrap().contains(why), "{event}");
        }
        None => {
            assert_eq!(code, 0, "{out}");
            assert_eq!(event["event"], "pins", "{event}");
            assert_eq!(event["test"], false, "{event}");
        }
    }
}

/// SECURITY: `--session-batch` is judged before anything runs:
/// a value that is not three or four whole numbers, or a shape x0ne Core's
/// session engine does not take (lanes past 32, a context not a whole number
/// of pages of 128, a chunk not 64 times a power of two), is a usage error
/// (2) that names the flag; nothing is created, no config announced.
#[test]
fn a_session_batch_flag_out_of_shape_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    for (value, says) in [
        ("32,16384", "--session-batch"),
        ("32,16384,512,0,1", "--session-batch"),
        ("32,16384,x", "--session-batch"),
        ("", "--session-batch"),
        ("33,16384,512", "batch.lanes"),
        ("0,16384,512", "batch.lanes"),
        ("32,16300,512", "batch.max_ctx"),
        ("32,16384,500", "batch.chunk"),
        ("32,16384,8192", "batch.chunk"),
    ] {
        let mut args = valid_args("/nonexistent/x0ne-cvm.json", "127.0.0.1:0");
        args.extend(["--session-batch", value].map(String::from));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, out, err) = run(&args, Stdio::null(), dir.path());
        assert_eq!(code, 2, "{value:?}: {out}{err}");
        assert!(err.contains(says), "{value:?}: {err}");
        assert!(out.is_empty(), "{value:?}: {out}");
    }
    assert!(!dir.path().join("run").exists() && !dir.path().join("state").exists());
}

/// SECURITY (invariants 7 and 8): `--session-batch
/// LANES,MAX_CTX,CHUNK[,PAGES]` writes the scope `sealed_caller` and that
/// shape into the config the relay announces (`pages` 0 when not given);
/// without it the config names no batch. For a model x0ne Core's session
/// engine does not take (Ministral 3), the relay refuses with 96 before the
/// config, which the lifecycle waits for before it creates a VM.
#[cfg(debug_assertions)]
#[test]
fn the_session_batch_flag_writes_the_scope_and_is_refused_for_ministral_before_the_config() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let config_of = |flags: &[&str], model: &str| {
        let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
        let at = args.iter().position(|a| a == "qwen3:0.6b").unwrap();
        args[at] = model.to_string();
        args.extend(flags.iter().map(|s| s.to_string()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, out, err) = run(&args, Stdio::null(), dir.path());
        let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap())
            .unwrap_or_else(|e| panic!("{flags:?} {model}: {e}: {out}{err}"));
        (code, event)
    };
    let batch_of = |event: &serde_json::Value| {
        let bytes = {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD
                .decode(event["config_b64"].as_str().unwrap())
                .unwrap()
        };
        x0ne_infer::cloud_config::parse(&bytes)
            .expect("a valid config")
            .config
            .batch
    };
    let (code, event) = config_of(&[], "qwen3:0.6b");
    assert_eq!(
        (code, &event["event"]),
        (2, &serde_json::json!("config")),
        "{event}"
    );
    assert_eq!(batch_of(&event), None);
    for (flag, pages) in [("32,16384,512", 0), ("4,4096,256,96", 96)] {
        let (code, event) = config_of(&["--session-batch", flag], "qwen3:0.6b");
        assert_eq!(code, 2, "stdin closed after the config: {event}");
        assert_eq!(event["event"], "config", "{event}");
        let shape: Vec<u32> = flag.split(',').map(|n| n.parse().unwrap()).collect();
        assert_eq!(
            batch_of(&event),
            Some(x0ne_infer::cloud_config::ScopedBatch::SealedCaller(
                x0ne_infer::cloud_config::SessionBatch {
                    lanes: shape[0],
                    max_ctx: shape[1],
                    chunk: shape[2],
                    pages,
                }
            ))
        );
    }
    let (code, event) = config_of(&["--session-batch", "32,16384,512"], "ministral3:14b");
    assert_eq!(code, 96, "{event}");
    assert_eq!(event["event"], "refused", "{event}");
    let reason = event["reason"].as_str().unwrap();
    assert!(
        reason.contains("Ministral 3") && reason.contains("nothing was created"),
        "{reason}"
    );
    // The same model without the flag gets its config.
    let (code, event) = config_of(&[], "ministral3:14b");
    assert_eq!(
        (code, &event["event"]),
        (2, &serde_json::json!("config")),
        "{event}"
    );
}

/// SECURITY (invariant 8): gpt-oss, which x0ne Core serves through Engine
/// one answer at a time and whose family the session batch's reader does not
/// take, asked with `--session-batch`: the relay refuses with 96 before the
/// config, by the family's name, so the lifecycle creates no VM. A failure
/// means a VM would be paid for a TD that refuses the model at its load.
#[cfg(debug_assertions)]
#[test]
fn the_session_batch_is_refused_for_gpt_oss_before_the_config() {
    let dir = tempfile::tempdir().unwrap();
    let reference = reference_file(dir.path());
    let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:0");
    let at = args.iter().position(|a| a == "qwen3:0.6b").unwrap();
    args[at] = "gpt-oss:20b".to_string();
    args.extend(["--session-batch", "32,16384,512"].map(String::from));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, out, err) = run(&args, Stdio::null(), dir.path());
    let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap_or("null"))
        .unwrap_or_else(|e| panic!("{e}: {out}{err}"));
    assert_eq!(code, 96, "{event} {err}");
    assert_eq!(event["event"], "refused", "{event}");
    let reason = event["reason"].as_str().unwrap();
    assert_eq!(
        reason,
        "gpt-oss:20b: the session batch serves Qwen3 dense only, not gpt_oss; \
         asked with a session batch, nothing was created"
    );
}

/// gpt-oss, whose family x0ne Core's engine of one answer at a time takes
/// since Engine drives its session, asked without `--session-batch`: the
/// relay writes its config, which names no batch, as for any model cloud mode
/// serves (`engine_takes`, the TD's own judgement at its load); so does
/// Ministral 3, whose owner may seal its weights. A failure means a model the
/// TD serves is refused before any VM, or is given a batch.
#[cfg(debug_assertions)]
#[test]
fn the_relay_gives_a_model_of_one_answer_at_a_time_its_config() {
    for (model, sealed) in [
        ("gpt-oss:20b", false),
        ("ministral3:14b", false),
        ("ministral3:14b", true),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let reference = reference_file(dir.path());
        let policy = policy_file(dir.path(), model);
        let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:8478");
        let at = args.iter().position(|a| a == "qwen3:0.6b").unwrap();
        args[at] = model.to_string();
        if sealed {
            args.extend(
                [
                    "--owner-key-from-client",
                    "--key-policy",
                    policy.to_str().unwrap(),
                ]
                .map(String::from),
            );
        }
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, out, err) = run(&args, Stdio::null(), dir.path());
        let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap_or("null"))
            .unwrap_or_else(|e| panic!("{model}, sealed {sealed}: {e}: {out}{err}"));
        assert_eq!(
            code, 2,
            "{model}, sealed {sealed}: stdin closed after the config: {event} {err}"
        );
        assert_eq!(
            event["event"], "config",
            "{model}, sealed {sealed}: {event}"
        );
        let bytes = {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD
                .decode(event["config_b64"].as_str().unwrap())
                .unwrap()
        };
        let loaded = x0ne_infer::cloud_config::parse(&bytes).expect("a valid config");
        assert_eq!(loaded.config.model, model);
        assert_eq!(
            loaded.config.batch, None,
            "{model}, sealed {sealed}: one answer at a time"
        );
        assert_eq!(
            loaded.config.sealed.is_some(),
            sealed,
            "{model}, sealed {sealed}: the owner's sealed weights named"
        );
    }
}

/// SECURITY: gpt-oss is served from the catalog's files alone: asked with
/// weights its owner sealed, whose digest is the owner's word, the relay
/// refuses with 96 by name before the config, so no VM is created; the TD
/// refuses the same config (`cloud_fetch::sealed_intake`). A failure: a
/// gpt-oss of other bytes, its reservation absent from its receipts.
#[cfg(debug_assertions)]
#[test]
fn gpt_oss_with_its_owners_sealed_weights_is_refused_before_the_config() {
    for model in ["gpt-oss:20b", "gpt-oss:120b"] {
        let dir = tempfile::tempdir().unwrap();
        let reference = reference_file(dir.path());
        let policy = policy_file(dir.path(), model);
        let mut args = valid_args(reference.to_str().unwrap(), "127.0.0.1:8478");
        let at = args.iter().position(|a| a == "qwen3:0.6b").unwrap();
        args[at] = model.to_string();
        args.extend(
            [
                "--owner-key-from-client",
                "--key-policy",
                policy.to_str().unwrap(),
            ]
            .map(String::from),
        );
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, out, err) = run(&args, Stdio::null(), dir.path());
        let event: serde_json::Value = serde_json::from_str(out.lines().next().unwrap_or("null"))
            .unwrap_or_else(|e| panic!("{model}: {e}: {out}{err}"));
        assert_eq!(code, 96, "{event} {err}");
        assert_eq!(event["event"], "refused", "{event}");
        let reason = event["reason"].as_str().unwrap();
        assert!(
            reason.starts_with(&format!("{model}: "))
                && reason.contains("sealed")
                && reason.ends_with("nothing was created"),
            "{reason}"
        );
    }
}
