# Tests

## Tests

```sh
cargo test -p x0ne-infer            # unit + integration, includes REAL fixtures
cargo test -p x0ne-infer --features nvml
```

The TCB tests run against a genuine TDX v4 quote and Intel PCS production
collateral, both vendored on 2026-08-20 under `x0ne-infer/tests/pcs_live/`,
and evaluated at a fixed date inside that collateral's validity window. The
flagship test asserts that a quote with a **perfect chain to the real Intel
root** is refused because its platform's TCB is below every level the
vendored collateral lists for it (all but the newest are out of date).
`tests/tcb_policy_live.rs` runs the `strict` TCB policy on the quote of the GCE run of
2026-10-18 and Intel PCS collateral vendored on 2026-10-22
(`pcs_live/2026-10-22/`): accepted under evaluation 22, refused under
Intel's default `standard` evaluation 20, refused once the collateral or the
PCK CRL is more than a day old or expired. `tests/root_crl_live.rs` verifies
Intel's root CA CRL of 2026-10-23 (`pcs_live/2026-10-23/`) under the pinned
root for the same quote and chain, refuses it outside its window or with one
bit flipped, and reads the production URL out of the root certificate's CRL
distribution point. `tests/real_model.rs` needs the model files and is ignored by
default. `tests/process_hardening.rs` probes the server from another process
of the same user: run as root, it prints `SKIPPED` and passes, because root
passes every check; `X0NE_REQUIRE_NON_ROOT=1` turns that into a failure, and
`make ci` sets it.

`x0ne-sdk` is a prototype of the caller's side of the TD's `/v2/e2e/*` routes
(the caller checks the TD's key and seals to it; `docs/sdk-e2e.md`).
`cargo test -p x0ne-sdk`, `cargo test -p x0ne-infer --lib
-- e2e_sdk_tests` (against the simulated TD), `cargo test -p x0ne-infer --lib
-- e2e_td_tests` (the TD's routes on synthetic TDX evidence, through a
recording carrier) and `make sdk-wasm` (the wasm32 build in Node) cover it.
`make e2e-local` adds the wasm32 build through the carrier and, with
`X0NE_E2E_QWEN3_DIR`, Qwen3-0.6B on CPU; no network.
`x0ne-sdk/tests/real_quote_2026_10_18.rs` replays the whole quote of the GCE
run of 2026-10-18 through the SDK, offline, on Intel's collateral of
2026-10-22 at a fixed clock: `verify_key` refuses it at `binding` (its
`report_data` binds the relay's channel), `verify_quote` accepts it to the
end on its own event log, Google's endorsement of its MRTD and the run's
reference, without pins, and an altered signature bit, pin, `report_data`,
collateral, PCK CRL, root CA CRL, endorsement, log event or PCK chain is
refused at its step.

`cargo test -p x0ne-infer --lib -- cloud_e2e_tests::system` runs the
whole-system scenarios (`x0ne-infer/src/system_e2e_tests.rs`): the platform
with its collateral, the TD and the relay as three child processes of the
test binary, each with its own keys, the test as the local client. A session
is answered whole, streamed and sealed, every receipt checked by the SDK, and
no process's stdout, stderr or file holds the session key, the bearer or a
question; a TD killed in the middle of a stream loses the session, and its
restart is given nothing; a relay that refuses exits with the code of its
refusal. Requests that fail (a token id the model has no embedding for, an
error in the middle of a generation, a panic, bodies that are no chat
request), plain and sealed, leave no word and no token id of theirs, and no
word of their answer, as text, hex or base64: not in the stdout or stderr
of the TD or of the platform, in either direction of the bytes between the
relay and the TD, in the status line and headers the relay re-emits around
a sealed answer (with the usage record a sealed request asks for), in the
sealed bytes, nor in the relay's journal and files. In one process: 56
clients on seven sessions, a busy TD, bodies past their cap, the middle
between the relay and the TD, the carrier of the sealed path, and the relay
and the SDK on one corpus of lying platforms. The TDX quote, Intel PCS and
Google's bucket are simulated, and the model is the tests' own: an echo, or,
for the requests that fail, a small Qwen3 on the CPU (candle, which no TD
serves) behind a backend that fails when asked. The shipped binaries
`x0ne-infer` and `x0ne-engine-proxy` take no test trust anchor and are not
what these scenarios run. `x0ne-infer/tests/served_writers.rs` lists each
place where the code a TD runs (x0ne-infer and the crates it links, the
Core backend included, which no CPU test drives) writes to its stdout or
stderr or through a log macro, with its text: a new one, or one whose
format changes, fails until it is read again.

Parsers of bytes from the network are fuzzed in two layers (`fuzz/README.md`):
seeded mutations of the real fixtures as ordinary tests (`hostile_bytes`,
`hostile_text`), in `make ci`; twelve coverage-guided cargo-fuzz targets in
`fuzz/`, a workspace of its own on a pinned nightly, the first five of which
`.github/workflows/fuzz.yml` runs; `make ci` runs none.
