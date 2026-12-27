//! Every place the served code writes where the host reads: its standard
//! output and error (the TD's journal), a `tracing` or `log` macro, or a child
//! process, which inherits both. Each such site in the non-test code of
//! x0ne-infer and of the crates it links (x0ne-confidential, x0ne-sdk, the
//! Core copy), and of x0ne-ohttp (linked by nothing today), is listed in
//! [`ALLOWED`] with its file and its text, and the text is the check of its
//! format. A new site, or a listed one whose text changes (a value added to
//! its format, an `{e}` or a `{:?}`), fails here until it is read again. No
//! listed site formats a value a request carries: the reason is next to each.
//!
//! The code read is the code a build compiles. Each crate is read from its
//! root files, following its `mod` declarations (and their `#[path]`), outside
//! the test items. A test item is an item under `#[cfg(test)]` or
//! `#[cfg(all(test, …))]`, attribute included: it ends at its `;` or `,`,
//! after its outermost `{…}`, or before the `}` that closes the block around
//! it, and only the brackets that are code count (not those of a comment, a
//! string or a char literal). Any other `cfg` is read as compiled: the CPU
//! reference of the tests (`candle-reference`, never in a served build) and
//! the Core backend (`cuda`) alike. Unsure, the cut takes less, so more is
//! read, never less.
//!
//! What this does not see: what a listed site is given. A site that prints a
//! variable (`{msg}`) is listed with the reason its callers give it no value
//! of a request; a helper that prints what it is passed has its callers listed
//! too ([`CALLS`]). The texts a request can reach are the subject of the
//! system tests (`system_e2e_tests.rs`), which plant values in requests and
//! look for them where the host reads.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The crates read, by their directory in the workspace and their root files.
/// x0ne-infer's own binaries other than `x0ne-infer` (`src/bin/`) run on the
/// caller's machine or the operator's, not in the TD.
const CRATES: &[(&str, &[&str])] = &[
    ("x0ne-infer", &["src/lib.rs", "src/main.rs"]),
    ("x0ne-confidential", &["src/lib.rs"]),
    ("x0ne-sdk", &["src/lib.rs"]),
    ("x0ne-core/runtime", &["src/lib.rs"]),
    ("x0ne-core/kernels", &["src/lib.rs"]),
    ("x0ne-ohttp", &["src/lib.rs"]),
];

/// A crate read here that the served binary does not link.
const NOT_LINKED: &[&str] = &["x0ne-ohttp"];

/// The macros that write: the standard ones, and those of `tracing` and `log`.
const MACROS: &[&str] = &[
    "println", "eprintln", "print", "eprint", "dbg", "trace", "debug", "info", "warn", "error",
    "event", "log",
];

/// The other ways out: the raw handles, a child process (it inherits them
/// unless told otherwise), any use of `tracing` or `log`, and the helpers
/// that print what they are given (`count_and_log` in `cloud_serve.rs`, the
/// relay's `say`). Each is listed with its whole statement.
const CALLS: &[&str] = &[
    "stdout()",
    "stderr()",
    "Stdio::inherit()",
    "Command::new(",
    "tracing::",
    "log::",
    "count_and_log(",
    "say(",
];

/// The files the host could read if a TD wrote to them; the TD has no other
/// terminal. A string naming one is listed with its statement.
const DEVICES: &[&str] = &["/dev/console", "/dev/kmsg", "/dev/tty"];

/// Every site, by its file and its text (comments out, whitespace closed up),
/// and why its format carries no value of a request. Two equal sites in one
/// file are listed twice.
const ALLOWED: &[(&str, &str, &str)] = &[
    (
        "x0ne-core/runtime/src/arena.rs",
        r#"eprintln!("x0ne-core: an allocation of {} bytes is kept, not freed: the zeroing of its {bytes} client bytes failed", self.mem.len())"#,
        CORE_KEPT,
    ),
    (
        "x0ne-core/runtime/src/engine.rs",
        r#"eprintln!("x0ne-core: client data not zeroed when the engine was dropped: {e}")"#,
        CORE_UNZEROED,
    ),
    (
        "x0ne-core/runtime/src/batch.rs",
        r#"eprintln!("x0ne-core: client data not zeroed when the batch was dropped: {e}")"#,
        CORE_UNZEROED,
    ),
    (
        "x0ne-core/runtime/src/session.rs",
        r#"eprintln!("x0ne-core: client data not zeroed when the session engine was dropped: {e}")"#,
        CORE_UNZEROED,
    ),
    (
        "x0ne-core/runtime/src/gpu.rs",
        r#"eprintln!("x0ne-core: {} page-locked host bytes are kept, not freed: the stream could not be drained to zero them", words * 4)"#,
        CORE_KEPT,
    ),
    (
        "x0ne-core/runtime/src/ops.rs",
        r#"eprintln!("x0ne-core: client data not zeroed: {e}")"#,
        CORE_UNZEROED,
    ),
    (
        "x0ne-engine-cloud/src/color.rs",
        r#"*ON.get_or_init(|| decide(std::io::stdout().is_terminal(), color_var))"#,
        TERMINAL,
    ),
    (
        "x0ne-engine-cloud/src/color.rs",
        r#"*ON.get_or_init(|| decide(std::io::stderr().is_terminal(), color_var))"#,
        TERMINAL,
    ),
    (
        "x0ne-infer/src/candle_backend.rs",
        r#"eprintln!("{}", spec.default_system_line(&digest_hex))"#,
        CANDLE,
    ),
    (
        "x0ne-infer/src/candle_backend.rs",
        r#"eprintln!("x0ne-infer: GPU serving limits: {context_tokens} tokens of context \ (model: {}), prefill chunk {prefill_chunk}, by length {table:?}", spec.decoder.max_position_embeddings)"#,
        CANDLE,
    ),
    (
        "x0ne-infer/src/cloud_fetch.rs",
        r#"eprintln!("x0ne-infer fetch: {e} (see --help)")"#,
        FETCH,
    ),
    (
        "x0ne-infer/src/cloud_fetch.rs",
        r#"eprintln!("x0ne-infer fetch: --cloud-config {e}")"#,
        FETCH,
    ),
    (
        "x0ne-infer/src/cloud_fetch.rs",
        r#"eprintln!("x0ne-infer fetch: {e}")"#,
        FETCH,
    ),
    (
        "x0ne-infer/src/cloud_fetch.rs",
        r#"eprintln!("x0ne-infer fetch: {model} into {store}")"#,
        FETCH,
    ),
    (
        "x0ne-infer/src/cloud_fetch.rs",
        r#"eprintln!("x0ne-infer fetch: {model}: {what} in {store}, verified")"#,
        FETCH,
    ),
    (
        "x0ne-infer/src/cloud_fetch.rs",
        r#"eprintln!("x0ne-infer fetch: {e}")"#,
        FETCH,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: {}", line(n))"#,
        COUNTED,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: re-attestation failed: {f}")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: session quote generated in {ms:.1} ms")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: session GPU evidence attested in {gpu_ms:.1} ms")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: session GPU evidence failed: {e}")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: session quote failed: {e:#}")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: session quote task failed")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: recipient quote failed: {e:#}")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: e2e key GPU verdict failed, code {}: {}", e.code, e.message)"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: e2e key quote failed: {e:#}")"#,
        ATTESTATION,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"eprintln!("x0ne-infer: accept: {e}")"#,
        IO,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"count_and_log(&state.stats.handshakes_dropped, |n| { format!("{} TLS handshakes in flight: dropped the oldest from {from} ({n} so far)", limits.max_in_flight) })"#,
        PEER,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"count_and_log(&stats_state.stats.handshake_timeouts, |n| { format!("TLS handshake from {source} not finished in {:?} ({n} so far)", limits.timeout) })"#,
        PEER,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"count_and_log(&stats_state.stats.classical_handshakes, |n| { format!("TLS handshake from {source} with key exchange {group:?}, not {:?} ({n} so far)", crate::tls::HYBRID_GROUP) })"#,
        KEY_EXCHANGE,
    ),
    (
        "x0ne-infer/src/cloud_serve.rs",
        r#"count_and_log(&stats_state.stats.head_timeouts, |n| { format!("no whole request head from {source} in {:?}, slow or idle: closed ({n} so far)", limits.head_timeout) })"#,
        PEER,
    ),
    (
        "x0ne-infer/src/core_batch.rs",
        r#"eprintln!("x0ne-infer: {STOPPED}: {why}")"#,
        BATCH_STOP,
    ),
    (
        "x0ne-infer/src/core_batch.rs",
        r#"eprintln!("x0ne-infer: {STOPPED}: its step thread panicked")"#,
        BATCH_STOP,
    ),
    (
        "x0ne-infer/src/core_batch.rs",
        r#"eprintln!("x0ne-infer: the batch engine's slots were not cleared: {why}")"#,
        BATCH_STOP,
    ),
    (
        "x0ne-infer/src/core_batch.rs",
        r#"eprintln!("x0ne-infer: the batch engine panicked clearing its slots")"#,
        BATCH_STOP,
    ),
    (
        "x0ne-infer/src/core_backend.rs",
        r#"eprintln!("x0ne-infer: core: copy {}, kernels {}, {}; {}", &facts.core_copy_sha256[..12], &facts.kernel_set_sha256[..12.min(facts.kernel_set_sha256.len())], facts.nvcc_release, facts.decode)"#,
        CORE_LOAD,
    ),
    (
        "x0ne-infer/src/core_backend.rs",
        r#"eprintln!("x0ne-infer: core: copy {}, kernels {}, {}; {}", &CORE_COPY_SHA256[..12], &kernel_set_sha256[..12.min(kernel_set_sha256.len())], nvcc_release, engine.describe())"#,
        CORE_LOAD,
    ),
    (
        "x0ne-infer/src/core_backend.rs",
        r#"eprintln!("x0ne-infer: core: copy {}, kernels {}, {}; {}", &CORE_COPY_SHA256[..12], &kernel_set_sha256[..12.min(kernel_set_sha256.len())], nvcc_release, engine.describe())"#,
        CORE_LOAD,
    ),
    (
        "x0ne-infer/src/core_backend/gpt_oss.rs",
        r#"eprintln!("x0ne-infer: core: copy {}, kernels {}, {}; {}", &facts.core_copy_sha256[..12], &facts.kernel_set_sha256[..12.min(facts.kernel_set_sha256.len())], facts.nvcc_release, facts.decode)"#,
        CORE_LOAD,
    ),
    (
        "x0ne-infer/src/egress.rs",
        r#"eprintln!("x0ne-infer egress: {route} -> {}", response.status().as_u16())"#,
        EGRESS,
    ),
    (
        "x0ne-infer/src/egress.rs",
        r#"eprintln!("x0ne-infer egress: serving {} routes, NVIDIA key: {held}", ROUTES.len())"#,
        EGRESS,
    ),
    (
        "x0ne-infer/src/egress.rs",
        r#"eprintln!("x0ne-infer egress: {e} (see --help)")"#,
        EGRESS,
    ),
    (
        "x0ne-infer/src/egress.rs",
        r#"eprintln!("x0ne-infer egress: --nras-key-file {e}")"#,
        EGRESS,
    ),
    (
        "x0ne-infer/src/egress.rs",
        r#"eprintln!("x0ne-infer egress: {e}")"#,
        EGRESS,
    ),
    (
        "x0ne-infer/src/egress.rs",
        r#"eprintln!("x0ne-infer egress: the server stopped")"#,
        EGRESS,
    ),
    (
        "x0ne-infer/src/egress.rs",
        r#"eprintln!("x0ne-infer egress: server error: {e}")"#,
        EGRESS,
    ),
    (
        "x0ne-infer/src/gate.rs",
        r#"tracing::info!(workload = %proof.identity().name, environment = ?proof.environment(), "binding: attested")"#,
        GATE,
    ),
    (
        "x0ne-infer/src/local_chat.rs",
        r#"let counter = std::io::stderr().is_terminal()"#,
        CHAT,
    ),
    (
        "x0ne-infer/src/local_chat.rs",
        r#"converse(&api, o.max_tokens, input, &mut std::io::stdout(), &mut std::io::stderr(), interactive, counter, crate::term_color::stderr_on(), streams_to(&std::io::stdout())).await"#,
        CHAT,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: process hardening: {e}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: process hardening: {e}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: tokio runtime: {e}")"#,
        STARTUP,
    ),
    ("x0ne-infer/src/main.rs", r#"print!("{USAGE}")"#, CLI),
    (
        "x0ne-infer/src/main.rs",
        r#"println!("x0ne-infer {}{}", env!("CARGO_PKG_VERSION"), git_suffix())"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("usage: x0ne-infer measurements <attestation.json> [--image <name>] [<reg>…]")"#,
        CLI,
    ),
    ("x0ne-infer/src/main.rs", r#"println!("{json}")"#, CLI),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer measurements: {}: {e}", x0ne_infer::argv::path_shown(path))"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("usage: x0ne-infer merge-shards <model-dir> <out/model.safetensors>")"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer merge-shards: {} tensors from {} shards into {output}", r.tensors, r.shards)"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer merge-shards: {e:#}")"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("usage: x0ne-infer seal <plain.safetensors> <sealed.out> (key in X0NE_INFER_KEY_HEX)")"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer seal: {e:#}")"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer seal: key must be 32 bytes")"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer seal: {}: {e}", x0ne_infer::argv::path_shown(input))"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer seal: {e:#}")"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer seal: {}: {e}", x0ne_infer::argv::path_shown(output))"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("sealed {} bytes -> {} ({} bytes)", plain.len(), output, sealed.len())"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"println!("weights_sha256 {}", hex(&sha256(&plain)))"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"println!("sealed_sha256 {}", hex(&sha256(&sealed)))"#,
        CLI,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"println!("sealed_size {}", sealed.len())"#,
        CLI,
    ),
    // `served_by_this_build`'s refusal: a fixed sentence.
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {msg}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {msg} (see --help)")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {msg}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {msg}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: --nras-key-file {e}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {msg}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: --expect-measurement {e}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: WARNING: {warning}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: pinning {} from {}", resolved.pins.iter().map(|m| m.register.as_str()).collect::<Vec<_>>().join(", "), resolved.origin)"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {e}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {msg}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: no evidence, not serving: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {e}, not serving")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: NRAS request refused before sending: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: local GPU certificate unreadable, not serving: {e}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: NRAS attestation failed, not serving: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: live TCB verification failed, not serving: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {}", disclosure.line)"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: gate refused, not serving: {refused}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: key refused, not serving: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {}: {e}", args.model_dir.join(name).display())"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: weights: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {msg}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: model load failed: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {e:#}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: bind failed: {e}")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: attested, serving on {} (model digest {})", listener.local_addr().map(|a| a.to_string()).unwrap_or_default(), model.model_digest_hex())"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: server error: {e}")"#,
        IO,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: GPU attested, serving on the CPU as --device cpu asks")"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: attested, reading {} from {}", entry.name, store.root.display())"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: attested, pulling {} into {}", entry.name, store.root.display())"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {} the sealed weights ({} bytes, sha256 {})", if source.is_offline() { "reading" } else { "fetching" }, src.size, cfg.sealed_sha256)"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {} base files verified; sealed weights {} wait for the owner's key", entry.name, cfg.sealed_sha256)"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {} served digest {} is the catalog's pin", entry.name, served.digest_hex)"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: attested, cloud mode: TLS on {} for client SPKI {}, key exchange {} (model {}, digest {})", listener.local_addr().map(|a| a.to_string()).unwrap_or_default(), loaded.config.client_spki_sha256, args.tls_key_exchange.group_names(), model.name, model.digest_hex)"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: {}", attestation.tcb_disclosure.line)"#,
        STARTUP,
    ),
    (
        "x0ne-infer/src/main.rs",
        r#"eprintln!("x0ne-infer: AMD SEV-SNP guest: no live TCB service, the standing lapses after {} s", anchors.tcb_policy.max_collateral_age_secs)"#,
        STARTUP,
    ),
    ("x0ne-infer/src/relay.rs", r#"eprintln!("{line}")"#, CLIENT),
    (
        "x0ne-infer/src/relay.rs",
        r#"self.say(&format!("x0ne-engine-proxy: {stage}: {detail}"))"#,
        CLIENT,
    ),
    (
        "x0ne-infer/src/relay.rs",
        r#"self.say(&term_color::paint(self.color, term_color::Style::Fail, &format!("x0ne-engine-proxy: REFUSED ({code}): {reason}")))"#,
        CLIENT,
    ),
    (
        "x0ne-infer/src/relay.rs",
        r#"eprintln!("x0ne-engine-proxy: control: {why}, ignored")"#,
        CLIENT,
    ),
    (
        "x0ne-infer/src/relay.rs",
        r#"eprintln!("x0ne-engine-proxy: control: a second connect, ignored")"#,
        CLIENT,
    ),
    (
        "x0ne-infer/src/relay.rs",
        r#"eprintln!("x0ne-engine-proxy: {e}")"#,
        CLIENT,
    ),
    (
        "x0ne-infer/src/relay.rs",
        r#"out.say(&format!("x0ne-engine-proxy: {}", term_color::verdict_line(env.color, &local_chat::printable(line))))"#,
        CLIENT,
    ),
    (
        "x0ne-infer/src/server.rs",
        r#"eprintln!("x0ne-infer: panic at {at}; payload withheld, it may quote a request")"#,
        PANIC,
    ),
    (
        "x0ne-infer/src/server.rs",
        r#"eprintln!("x0ne-infer: descriptor table not grown before the first accept: {refused}")"#,
        IO,
    ),
    (
        "x0ne-infer/src/session_batch.rs",
        r#"eprintln!("x0ne-infer: session batch across callers: {late} {what}")"#,
        "how many since the start, said at 1, 2, 4, 8..., and one of two fixed names \
         (`&'static str`): no lane, no caller and no length",
    ),
    (
        "x0ne-infer/src/session_batch.rs",
        r#"eprintln!("x0ne-infer: {STOPPED}: {why}")"#,
        SESSION_STOP,
    ),
    (
        "x0ne-infer/src/session_batch.rs",
        r#"eprintln!("x0ne-infer: {STOPPED}: its step thread panicked")"#,
        SESSION_STOP,
    ),
    (
        "x0ne-infer/src/session_batch.rs",
        r#"eprintln!("x0ne-infer: the session engine's lanes were not cleared: {why}")"#,
        SESSION_STOP,
    ),
    (
        "x0ne-infer/src/session_batch.rs",
        r#"eprintln!("x0ne-infer: the session engine panicked clearing its lanes")"#,
        SESSION_STOP,
    ),
    (
        "x0ne-infer/src/startup.rs",
        r#"Some(boot) => writeln!(std::io::stderr(), "x0ne-infer: start-up: {} +{:.3} s ({:.3} s since the process began, {:.3} s since boot)", stage.name(), took.as_secs_f64(), at.process.as_secs_f64(), boot.as_secs_f64()), None => writeln!(std::io::stderr(), "x0ne-infer: start-up: {} +{:.3} s ({:.3} s since the process began, boot clock unreadable)", stage.name(), took.as_secs_f64(), at.process.as_secs_f64()),"#,
        TIMELINE,
    ),
    (
        "x0ne-infer/src/tcb_standing.rs",
        r#"eprintln!("x0ne-infer: platform standing renewed against live Intel PCS: {}{}", said.unwrap_or_default(), standing.disclosure().map(|d| format!("; {}", d.line)).unwrap_or_default())"#,
        STANDING,
    ),
    (
        "x0ne-infer/src/tcb_standing.rs",
        r#"eprintln!("x0ne-infer: platform standing not renewed, last verdict stands: {why}")"#,
        STANDING,
    ),
    (
        "x0ne-infer/src/tcb_standing.rs",
        r#"eprintln!("x0ne-infer: platform standing lost, not answering: {reason}")"#,
        STANDING,
    ),
];

/// Why a site carries no value of a request, by kind of site.
const STARTUP: &str = "x0ne-infer before it serves: arguments, measurements, evidence, the key, \
    the model, the listener; no request has been read";
const CLI: &str = "a sub-command of x0ne-infer that serves nothing: usage, version, measurements, \
    merge-shards, seal";
const FETCH: &str = "x0ne-infer fetch, before the server starts: the model into the store";
const EGRESS: &str = "x0ne-infer egress, the process that forwards the attestation calls of its \
    route table: no chat request reaches it";
const ATTESTATION: &str = "a session's or a key's attestation: what failed in the evidence stack, \
    or how long it took; no chat request reaches it";
const COUNTED: &str = "count_and_log prints the line its callers build, each listed (PEER)";
const PEER: &str = "a connection dropped or late before its request head: the peer's address, \
    the limit, a count";
const KEY_EXCHANGE: &str = "a handshake that finished without the hybrid group, before its \
    request head: the peer's address, the group this end computed its keys with, the hybrid \
    group's name, a count";
const IO: &str = "an accept or server error below HTTP: an I/O error";
const PANIC: &str = "the panic hook: the location only, the payload withheld";
const TIMELINE: &str = "the start-up timeline, both formats: a stage's name of a closed list \
    (Stage::name) and three clock readings; Timeline::mark takes a stage and no text";
const STANDING: &str = "the platform's TCB standing, re-read from Intel PCS: verdicts and reasons";
const CORE_LOAD: &str = "Core at load (at start, or once the owner's key opens the sealed \
    weights), before any chat request: copy and kernel digests, nvcc release, decode settings, \
    or the blind batch's public shape and its layout in the arena, or the session batch's shape \
    (lanes, context, pages, chunk, buckets, graph nodes) and its arena's size";
const CORE_KEPT: &str = "Core keeps memory whose zeroing failed: its size, and that of its \
    client regions; the engine's arena and page-locked buffers are laid out at load from the \
    config, and the per-call arenas of Kernels serve no request (x0ne-infer calls Engine only)";
const CORE_UNZEROED: &str = "Core's error of a failed zeroing: a region's label, an offset and \
    a length in the arena's layout, the driver's or the event's failure; the runtime's error \
    texts carry no value of a request (x0ne-core/runtime/src/error.rs)";
const BATCH_STOP: &str = "the batch's step thread stopped or ended: a fixed text, a slot's \
    index, or the error of the engine's step or clear, which by the contract of \
    core_batch::BatchStep names no value of a request, a formatted one withheld \
    (backend::disclosed); the panic's payload withheld";
const SESSION_STOP: &str = "the session batch's step thread stopped or ended: a fixed text, a \
    lane's index, or the error of the engine's open, step or clear, which by the contract of \
    session_batch::SessionStep names no value of a request, a formatted one withheld \
    (backend::disclosed; x0ne Core's errors reach it through core_backend's step_error); the \
    panic's payload withheld";
const CANDLE: &str = "candle-reference at load: the tests' CPU reference, in no served build \
    (tests/served_build.rs)";
const GATE: &str = "a tracing event, and no subscriber is installed (none in Cargo.lock): the \
    workload's name and environment";
const CLIENT: &str = "the relay (x0ne-engine-proxy), on the caller's machine: its stages, \
    refusals and the TD's verdict lines";
const CHAT: &str = "the chat of x0ne-engine-proxy, on the caller's machine: the answer, to the \
    person who asked";
const TERMINAL: &str = "whether stdout or stderr is a terminal: writes nothing";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Code,
    /// A string or a char literal.
    Text,
    Comment,
    /// Code of a test item.
    Test,
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace")
        .to_path_buf()
}

fn ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Per byte: code, a literal or a comment. A lifetime (`'a`) is code.
fn kinds(s: &str) -> Vec<Kind> {
    let b = s.as_bytes();
    let mut kind = vec![Kind::Code; b.len()];
    let mut i = 0;
    while i < b.len() {
        let span = if b[i..].starts_with(b"//") {
            let end = b[i..]
                .iter()
                .position(|&c| c == b'\n')
                .map_or(b.len(), |p| i + p);
            Some((end, Kind::Comment))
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
            Some((j.min(b.len()), Kind::Comment))
        } else if let Some(end) = raw_string_end(b, i) {
            Some((end, Kind::Text))
        } else if b[i] == b'"' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            Some(((j + 1).min(b.len()), Kind::Text))
        } else if b[i] == b'\'' && b.get(i + 1) == Some(&b'\\') {
            let j = (i + 3).min(b.len());
            let end = b[j..]
                .iter()
                .position(|&c| c == b'\'')
                .map_or(b.len(), |p| j + p + 1);
            Some((end, Kind::Text))
        } else if b[i] == b'\'' {
            let len = s[i + 1..].chars().next().map_or(0, char::len_utf8);
            (len > 0 && b.get(i + 1 + len) == Some(&b'\'')).then_some((i + 2 + len, Kind::Text))
        } else {
            None
        };
        match span {
            Some((end, k)) => {
                kind[i..end].fill(k);
                i = end;
            }
            None => i += 1,
        }
    }
    kind
}

/// End of a raw string (`r"…"`, `r#"…"#`, `br…`, `cr…`) starting at `i`.
fn raw_string_end(b: &[u8], i: usize) -> Option<usize> {
    let prefixed = |k: usize| matches!(b[k], b'b' | b'c') && (k == 0 || !ident(b[k - 1]));
    if b[i] != b'r' || (i > 0 && ident(b[i - 1]) && !prefixed(i - 1)) {
        return None;
    }
    let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
    if b.get(i + 1 + hashes) != Some(&b'"') {
        return None;
    }
    let mut close = vec![b'#'; hashes + 1];
    close[0] = b'"';
    let body = i + 2 + hashes;
    Some(
        b[body..]
            .windows(close.len())
            .position(|w| w == close.as_slice())
            .map_or(b.len(), |p| body + p + close.len()),
    )
}

/// The code of `s[from..to]` without whitespace.
fn code_text(s: &str, kind: &[Kind], from: usize, to: usize) -> String {
    let kept: Vec<u8> = (from..to)
        .filter(|&i| kind[i] == Kind::Code && !s.as_bytes()[i].is_ascii_whitespace())
        .map(|i| s.as_bytes()[i])
        .collect();
    String::from_utf8_lossy(&kept).into_owned()
}

/// The end of the bracket that opens at `open` (one past its closer), code
/// brackets only.
fn matching(b: &[u8], kind: &[Kind], open: usize) -> usize {
    let mut depth = 0usize;
    for (j, &c) in b.iter().enumerate().skip(open) {
        if kind[j] != Kind::Code {
            continue;
        }
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return j + 1;
                }
            }
            _ => {}
        }
    }
    b.len()
}

/// The end of the item that follows an attribute ending at `from`.
fn item_end(b: &[u8], kind: &[Kind], from: usize) -> usize {
    let mut depth = 0usize; // ( and [
    for i in from..b.len() {
        if kind[i] != Kind::Code {
            continue;
        }
        match b[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' if depth > 0 => depth -= 1,
            b')' | b']' | b'}' if depth == 0 => return i,
            b';' | b',' if depth == 0 => return i + 1,
            b'{' if depth == 0 => return matching(b, kind, i),
            _ => {}
        }
    }
    b.len()
}

/// `kind` with every test item marked [`Kind::Test`].
fn cut_tests(s: &str, mut kind: Vec<Kind>) -> Vec<Kind> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if kind[i] == Kind::Code && b[i..].starts_with(b"#") {
            let open =
                (i + 1..b.len()).find(|&j| kind[j] == Kind::Code && !b[j].is_ascii_whitespace());
            if let Some(open) = open.filter(|&o| b[o] == b'[') {
                let close = matching(b, &kind, open);
                let attr = code_text(s, &kind, i, close);
                if attr == "#[cfg(test)]" || attr.starts_with("#[cfg(all(test,") {
                    let end = item_end(b, &kind, close);
                    for k in &mut kind[i..end] {
                        if *k == Kind::Code {
                            *k = Kind::Test;
                        }
                    }
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }
    kind
}

/// A source file, read with its kinds; `tests` says whether its test items
/// count as code (the walk that checks every file is reached) or not.
struct Source {
    path: PathBuf,
    text: String,
    kind: Vec<Kind>,
}

fn read_source(path: &Path, tests: bool) -> Source {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let lexed = kinds(&text);
    let kind = if tests {
        lexed
    } else {
        cut_tests(&text, lexed)
    };
    Source {
        path: path.to_path_buf(),
        text,
        kind,
    }
}

/// The files the `mod` declarations of `src` load. A file loaded through a
/// `#[path]` owns its directory, as `lib.rs` and `mod.rs` do.
fn declared_modules(src: &Source, owns_dir: bool) -> Vec<(PathBuf, bool)> {
    let (s, b, kind) = (&src.text, src.text.as_bytes(), &src.kind);
    let dir = src.path.parent().expect("a directory").to_path_buf();
    let own = if owns_dir {
        dir.clone()
    } else {
        dir.join(src.path.file_stem().expect("a stem"))
    };
    let mut found = Vec::new();
    let (mut depth, mut inline, mut pending): (usize, Vec<(String, usize)>, Option<String>) =
        (0, Vec::new(), None);
    let mut i = 0;
    while i < b.len() {
        if kind[i] != Kind::Code {
            i += 1;
            continue;
        }
        match b[i] {
            b'{' => {
                depth += 1;
                if let Some(name) = pending.take() {
                    inline.push((name, depth));
                }
            }
            b'}' => {
                if inline.last().is_some_and(|(_, d)| *d == depth) {
                    inline.pop();
                }
                depth = depth.saturating_sub(1);
            }
            b'm' if b[i..].starts_with(b"mod")
                && (i == 0 || !(ident(b[i - 1]) || b[i - 1] == b'.'))
                && b.get(i + 3).is_some_and(u8::is_ascii_whitespace) =>
            {
                let start = (i + 3..b.len())
                    .find(|&j| !b[j].is_ascii_whitespace())
                    .unwrap_or(b.len());
                let end = (start..b.len()).find(|&j| !ident(b[j])).unwrap_or(b.len());
                let name = s[start..end].trim_start_matches("r#").to_string();
                let after = (end..b.len()).find(|&j| !b[j].is_ascii_whitespace());
                match after.map(|j| b[j]) {
                    Some(b'{') => pending = Some(name),
                    Some(b';') => {
                        let head = (0..i)
                            .rev()
                            .find(|&j| kind[j] == Kind::Code && matches!(b[j], b';' | b'{' | b'}'))
                            .map_or(0, |j| j + 1);
                        let path_attr = path_attribute(s, kind, head, i);
                        let names: Vec<&str> = inline.iter().map(|(n, _)| n.as_str()).collect();
                        let file = match path_attr {
                            Some(p) => {
                                assert!(
                                    names.is_empty(),
                                    "{}: a #[path] module inside an inline module: not read here",
                                    src.path.display()
                                );
                                (dir.join(p), true)
                            }
                            None => {
                                let base = names.iter().fold(own.clone(), |d, n| d.join(n));
                                let flat = base.join(format!("{name}.rs"));
                                let nested = base.join(&name).join("mod.rs");
                                match (flat.is_file(), nested.is_file()) {
                                    (true, false) => (flat, false),
                                    (false, true) => (nested, true),
                                    other => panic!(
                                        "{}: mod {name}: {other:?} for {} and {}",
                                        src.path.display(),
                                        flat.display(),
                                        nested.display()
                                    ),
                                }
                            }
                        };
                        found.push(file);
                    }
                    _ => {}
                }
                i = end;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    found
}

/// The literal of a `#[path = "…"]` among the attributes in `s[from..to]`.
fn path_attribute(s: &str, kind: &[Kind], from: usize, to: usize) -> Option<String> {
    let at = (from..to).find(|&j| {
        kind[j] == Kind::Code && code_text(s, kind, j, (j + 16).min(to)).starts_with("#[path=")
    })?;
    let open = (at..to).find(|&j| kind[j] == Kind::Text)?;
    let close = (open..to).find(|&j| kind[j] != Kind::Text).unwrap_or(to);
    let literal = s[open..close].trim_start_matches('r').trim_matches('#');
    Some(literal.trim_matches('"').to_string())
}

/// Every file the roots load, each with whether it owns its directory.
fn walk(roots: &[PathBuf], tests: bool) -> BTreeSet<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut todo: Vec<(PathBuf, bool)> = roots.iter().map(|r| (r.clone(), true)).collect();
    while let Some((path, owns_dir)) = todo.pop() {
        let path = path
            .canonicalize()
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        if !seen.insert(path.clone()) {
            continue;
        }
        let src = read_source(&path, tests);
        assert!(
            !code_text(&src.text, &src.kind, 0, src.text.len()).contains("include!("),
            "{}: include! is not followed here",
            path.display()
        );
        todo.extend(declared_modules(&src, owns_dir));
    }
    seen
}

fn rust_files(dir: &Path, out: &mut BTreeSet<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let p = entry.expect("an entry").path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.insert(p.canonicalize().expect("canonical"));
        }
    }
}

fn roots() -> Vec<PathBuf> {
    let ws = &workspace();
    CRATES
        .iter()
        .flat_map(|(dir, files)| files.iter().map(move |f| ws.join(dir).join(f)))
        .collect()
}

/// A place that writes: its file, line, byte span and text.
struct Site {
    file: String,
    line: usize,
    start: usize,
    text: String,
}

/// `s[from..to]` without comments, its whitespace closed up: one space where
/// the source has any, none inside brackets or before a `,`, `.` or `;`, no
/// trailing comma. Literals are kept, their runs of whitespace one space.
fn flatten(s: &str, kind: &[Kind], from: usize, to: usize) -> String {
    let mut out = String::new();
    let mut space = false;
    for (i, c) in s[from..to].char_indices() {
        match kind[from + i] {
            Kind::Comment | Kind::Test => space = true,
            Kind::Code if c.is_whitespace() => space = true,
            // A string continued on the next line reads as one space.
            Kind::Text if c.is_whitespace() => {
                if !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            _ => {
                if space && !out.is_empty() && !out.ends_with(['(', '[']) && !")],.;".contains(c) {
                    out.push(' ');
                }
                if matches!(c, ')' | ']') && out.ends_with(',') {
                    out.pop();
                }
                out.push(c);
                space = false;
            }
        }
    }
    out
}

/// The statement around byte `at`: from after the code `;`, `{` or `}`
/// before it to the next `;` (or unmatched closer) outside brackets.
fn statement(b: &[u8], kind: &[Kind], at: usize) -> (usize, usize) {
    let after = (0..at)
        .rev()
        .find(|&j| kind[j] == Kind::Code && matches!(b[j], b';' | b'{' | b'}'))
        .map_or(0, |j| j + 1);
    let start = (after..at)
        .find(|&j| matches!(kind[j], Kind::Code | Kind::Text) && !b[j].is_ascii_whitespace())
        .unwrap_or(at);
    let mut depth = 0usize;
    for (j, &c) in b.iter().enumerate().skip(start) {
        if kind[j] != Kind::Code {
            continue;
        }
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' | b';' if depth == 0 => return (start, j),
            b')' | b']' | b'}' => depth -= 1,
            _ => {}
        }
    }
    (start, b.len())
}

/// The sites of one file.
fn sites(src: &Source, file: &str) -> Vec<Site> {
    let (s, b, kind) = (&src.text, src.text.as_bytes(), &src.kind);
    let code = |j: usize| kind.get(j) == Some(&Kind::Code);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for i in 0..b.len() {
        if kind[i] == Kind::Text {
            if DEVICES.iter().any(|d| b[i..].starts_with(d.as_bytes())) {
                spans.push(statement(b, kind, i));
            }
            continue;
        }
        if !code(i) || (i > 0 && ident(b[i - 1])) {
            continue;
        }
        {
            // A macro: its name, `!`, then its brackets.
            let end = (i..b.len()).find(|&j| !ident(b[j])).unwrap_or(b.len());
            if MACROS.iter().any(|m| &b[i..end] == m.as_bytes()) {
                let bang = (end..b.len()).find(|&j| !b[j].is_ascii_whitespace());
                if let Some(bang) = bang.filter(|&j| b[j] == b'!' && code(j)) {
                    let open = (bang + 1..b.len()).find(|&j| !b[j].is_ascii_whitespace());
                    if let Some(open) = open.filter(|&j| matches!(b[j], b'(' | b'[' | b'{')) {
                        let mut start = i;
                        while start >= 2 && b[start - 1] == b':' && b[start - 2] == b':' {
                            start -= 2;
                            while start > 0 && ident(b[start - 1]) {
                                start -= 1;
                            }
                        }
                        spans.push((start, matching(b, kind, open)));
                        continue;
                    }
                }
            }
            if let Some(call) = CALLS.iter().find(|c| b[i..].starts_with(c.as_bytes())) {
                // `fn count_and_log(` is the helper itself, not a call.
                let mut j = i;
                while j > 0 && b[j - 1].is_ascii_whitespace() {
                    j -= 1;
                }
                let defined = j >= 2 && &b[j - 2..j] == b"fn" && (j == 2 || !ident(b[j - 3]));
                if !defined && (i..i + call.len()).all(code) {
                    spans.push(statement(b, kind, i));
                }
            }
        }
    }
    spans.sort_unstable();
    let mut out: Vec<Site> = Vec::new();
    let mut covered = 0;
    for (start, end) in spans {
        if start < covered {
            continue;
        }
        covered = end;
        out.push(Site {
            file: file.to_string(),
            line: s[..start].matches('\n').count() + 1,
            start,
            text: flatten(s, kind, start, end),
        });
    }
    out
}

/// Every site of the code the crates compile, by file relative to the
/// workspace.
fn all_sites() -> (Vec<Site>, BTreeMap<String, Source>) {
    let ws = workspace().canonicalize().expect("canonical");
    let mut found = Vec::new();
    let mut sources = BTreeMap::new();
    for path in walk(&roots(), false) {
        let src = read_source(&path, false);
        let file = path
            .strip_prefix(&ws)
            .unwrap_or_else(|_| panic!("{} is outside the workspace", path.display()))
            .display()
            .to_string();
        found.extend(sites(&src, &file));
        sources.insert(file, src);
    }
    (found, sources)
}

/// `text` as a raw string literal, to paste into [`ALLOWED`].
fn raw(text: &str) -> String {
    let hashes = (1..64)
        .find(|&n| !text.contains(&format!("\"{}", "#".repeat(n))))
        .expect("fewer than 64 `#` in a row");
    let h = "#".repeat(hashes);
    format!("r{h}\"{text}\"{h}")
}

/// SECURITY: every writer of the served code is listed with its text, and the
/// list holds no site that is gone. A failure names each site: read it, and
/// list it with the reason its format carries no value of a request, or
/// remove it.
#[test]
fn every_writer_of_the_served_code_is_listed_with_its_text() {
    let (found, _) = all_sites();
    let mut listed: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for (file, text, why) in ALLOWED {
        assert!(!why.trim().is_empty(), "{file}: {text}: no reason given");
        *listed.entry((file, text)).or_default() += 1;
    }
    let mut unlisted = Vec::new();
    for site in &found {
        match listed.get_mut(&(site.file.as_str(), site.text.as_str())) {
            Some(n) if *n > 0 => *n -= 1,
            _ => unlisted.push(format!(
                "{}:{}\n    (\"{}\", {}, \"…\"),",
                site.file,
                site.line,
                site.file,
                raw(&site.text)
            )),
        }
    }
    let stale: Vec<String> = listed
        .iter()
        .filter(|(_, n)| **n > 0)
        .map(|((file, text), n)| format!("{file}: {text} ({n} more listed than found)"))
        .collect();
    assert!(
        unlisted.is_empty() && stale.is_empty(),
        "{} of {} sites unlisted:\n{}\nlisted, not found:\n{}",
        unlisted.len(),
        found.len(),
        unlisted.join("\n"),
        stale.join("\n")
    );
}

/// SECURITY: the Core backend, which serves in the TD, writes only while it
/// loads (`CoreModel::load`, `load_batch` for the blind batch or
/// `load_session` for the session batch: the copy, its kernels and the
/// device, before any chat request): a session's step, a batch's step, their
/// decisions and their errors write nothing. A failure names the site outside
/// the three.
#[test]
fn the_core_backend_writes_only_in_load() {
    let (found, sources) = all_sites();
    let file = "x0ne-infer/src/core_backend.rs";
    let src = sources.get(file).expect("core_backend.rs is read");
    let (s, b, kind) = (&src.text, src.text.as_bytes(), &src.kind);
    let code_at = |needle: &str| -> Vec<usize> {
        s.match_indices(needle)
            .map(|(i, _)| i)
            .filter(|&i| kind[i] == Kind::Code)
            .collect()
    };
    let model = code_at("impl CoreModel {");
    assert_eq!(
        model.len(),
        1,
        "core_backend.rs: one impl CoreModel, found {model:?}"
    );
    let body_of = |at: usize, name: &str| {
        let open = (at..b.len())
            .find(|&j| kind[j] == Kind::Code && b[j] == b'{')
            .unwrap_or_else(|| panic!("{name} has a body"));
        open..matching(b, kind, open)
    };
    let load = code_at("fn load(")
        .into_iter()
        .find(|&i| i > model[0])
        .expect("CoreModel::load");
    let batch = code_at("fn load_batch(");
    assert_eq!(
        batch.len(),
        1,
        "core_backend.rs: one fn load_batch, found {batch:?}"
    );
    let session = code_at("fn load_session(");
    assert_eq!(
        session.len(),
        1,
        "core_backend.rs: one fn load_session, found {session:?}"
    );
    let bodies = [
        body_of(load, "load"),
        body_of(batch[0], "load_batch"),
        body_of(session[0], "load_session"),
    ];
    let outside: Vec<String> = found
        .iter()
        .filter(|site| site.file == file && !bodies.iter().any(|body| body.contains(&site.start)))
        .map(|site| format!("{file}:{}: {}", site.line, site.text))
        .collect();
    assert!(outside.is_empty(), "outside load:\n{}", outside.join("\n"));
}

/// SECURITY: gpt-oss on Core (`core_backend/gpt_oss.rs`), which serves in the
/// TD, writes only while it loads (`GptOssModel::load`: the copy, its kernels
/// and the device, before any chat request): its session's steps, the
/// harmony split and their errors write nothing. A failure names the site
/// outside `load`.
#[test]
fn the_gpt_oss_model_writes_only_in_load() {
    let (found, sources) = all_sites();
    let file = "x0ne-infer/src/core_backend/gpt_oss.rs";
    let src = sources.get(file).expect("gpt_oss.rs is read");
    let (s, b, kind) = (&src.text, src.text.as_bytes(), &src.kind);
    let code_at = |needle: &str| -> Vec<usize> {
        s.match_indices(needle)
            .map(|(i, _)| i)
            .filter(|&i| kind[i] == Kind::Code)
            .collect()
    };
    let model = code_at("impl GptOssModel {");
    assert_eq!(
        model.len(),
        1,
        "gpt_oss.rs: one impl GptOssModel, found {model:?}"
    );
    let load = code_at("fn load(")
        .into_iter()
        .find(|&i| i > model[0])
        .expect("GptOssModel::load");
    let open = (load..b.len())
        .find(|&j| kind[j] == Kind::Code && b[j] == b'{')
        .expect("load has a body");
    let body = open..matching(b, kind, open);
    let sites: Vec<_> = found.iter().filter(|site| site.file == file).collect();
    assert_eq!(
        sites.len(),
        1,
        "gpt_oss.rs writes once, at load: {}",
        sites.len()
    );
    let outside: Vec<String> = sites
        .iter()
        .filter(|site| !body.contains(&site.start))
        .map(|site| format!("{file}:{}: {}", site.line, site.text))
        .collect();
    assert!(outside.is_empty(), "outside load:\n{}", outside.join("\n"));
}

/// The walk reads every file of the crates: each `.rs` under their `src/` is
/// loaded by a `mod` of a root, a binary or a test module. A failure names a
/// file the walk did not reach, so a writer in it would go unseen.
#[test]
fn the_walk_reaches_every_file_of_the_crates() {
    let ws = workspace();
    let mut roots = roots();
    let mut files = BTreeSet::new();
    for (dir, _) in CRATES {
        rust_files(&ws.join(dir).join("src"), &mut files);
        let bin = ws.join(dir).join("src/bin");
        if bin.is_dir() {
            let mut bins = BTreeSet::new();
            rust_files(&bin, &mut bins);
            roots.extend(bins.into_iter().filter(|p| {
                p.parent() == Some(bin.canonicalize().expect("canonical").as_path())
                    || p.file_name().is_some_and(|n| n == "main.rs")
            }));
        }
    }
    let reached = walk(&roots, true);
    let missed: Vec<String> = files
        .difference(&reached)
        .map(|p| p.display().to_string())
        .collect();
    assert!(missed.is_empty(), "not reached:\n{}", missed.join("\n"));
    let served = walk(&self::roots(), false);
    assert!(
        served.len() < reached.len(),
        "the cut left every test module: {} files",
        served.len()
    );
}

/// The crates read are the ones the served binary links: x0ne-infer's
/// `[dependencies]` with a path, and theirs, recursively (every target).
/// A failure means a workspace crate is linked and not read here, or one is
/// read that this list says is not linked.
#[test]
fn the_crates_read_are_the_ones_linked() {
    let ws = workspace().canonicalize().expect("canonical");
    let mut linked = BTreeSet::new();
    let mut todo = vec![ws.join("x0ne-infer")];
    while let Some(dir) = todo.pop() {
        let rel = dir
            .strip_prefix(&ws)
            .expect("in the workspace")
            .display()
            .to_string();
        if !linked.insert(rel) {
            continue;
        }
        let manifest: toml::Table = std::fs::read_to_string(dir.join("Cargo.toml"))
            .expect("Cargo.toml")
            .parse()
            .expect("toml");
        let mut tables: Vec<&toml::Table> = manifest
            .get("dependencies")
            .and_then(|d| d.as_table())
            .into_iter()
            .collect();
        if let Some(targets) = manifest.get("target").and_then(|t| t.as_table()) {
            tables.extend(
                targets
                    .values()
                    .filter_map(|t| t.get("dependencies").and_then(|d| d.as_table())),
            );
        }
        for path in tables
            .iter()
            .flat_map(|t| t.values())
            .filter_map(|d| d.get("path").and_then(|p| p.as_str()))
        {
            todo.push(dir.join(path).canonicalize().expect("a path dependency"));
        }
    }
    let read: BTreeSet<String> = CRATES
        .iter()
        .map(|(d, _)| (*d).to_string())
        .filter(|d| !NOT_LINKED.contains(&d.as_str()))
        .collect();
    assert_eq!(linked, read);
}

/// How the cut finds a test item, and what a site is, on a sample: the items
/// under `cfg(test)` go, brackets in comments, strings and chars do not count,
/// what follows a test module is read, and a writer's text is its invocation
/// or, for a call, its statement.
#[test]
fn the_cut_and_the_sites_on_a_sample() {
    let source = r##"pub fn a() { eprintln!("a: {}", 1,); }
#[cfg(test)]
mod tests {
    // }
    const S: &str = "}\"}";
    const R: &str = r#"}"#;
    const C: [char; 3] = ['}', '\'', '\u{7d}'];
    fn f<'a>(x: &'a str) -> &'a str { println!("{x}"); x }
    /* } /* } */ } */
}
pub fn after() {
    let _ = writeln!(std::io::stderr(), "b {}",
        2);
    tracing::info!(n = 3, "c"); // eprintln!("d")
}
#[cfg(all(test, unix))]
fn g() { dbg!(1); }
pub struct P {
    #[cfg(test)]
    t: u8,
    pub kept: u8,
}
const L: &str = "println!(\"not code\")";
fn count_and_log(n: u64) {}
fn h() { count_and_log(4) }
"##;
    let src = Source {
        path: PathBuf::from("sample.rs"),
        text: source.to_string(),
        kind: cut_tests(source, kinds(source)),
    };
    let texts: Vec<(usize, String)> = sites(&src, "sample.rs")
        .into_iter()
        .map(|s| (s.line, s.text))
        .collect();
    assert_eq!(
        texts,
        [
            (1, r#"eprintln!("a: {}", 1)"#.to_string()),
            (
                12,
                r#"let _ = writeln!(std::io::stderr(), "b {}", 2)"#.to_string()
            ),
            (14, r#"tracing::info!(n = 3, "c")"#.to_string()),
            (25, "count_and_log(4)".to_string()),
        ]
    );
    let kept = code_text(source, &src.kind, 0, source.len());
    assert!(
        kept.contains("}pubfnafter(){") && kept.contains("pubstructP{pubkept:u8,}"),
        "{kept}"
    );
    assert!(
        !kept.contains("modtests") && !kept.contains("fng()"),
        "{kept}"
    );
}
