# Fuzzing the parsers

Two layers. The hostile-bytes suites run in `make ci`, as ordinary tests. The
coverage-guided targets of this directory run in `.github/workflows/fuzz.yml`,
under libFuzzer, with a nightly compiler of their own.

## What runs today: the hostile-bytes suites

Seeded, deterministic mutation of the real fixtures, as ordinary `cargo test`,
with no dependency beyond the workspace's.

| Suite | Formats |
|---|---|
| `x0ne-infer/src/hostile_bytes_tests.rs` | TD quote layout, PCK chain, Intel collateral and CRLs, SNP report and evidence, CC event log, TDVF metadata, OVMF footer table and SEV metadata, Google's launch endorsement and its signer certificate, OpenPGP keys and signatures, OCSP responses and a delegated responder's certificate, NVIDIA's NRAS signing leaves, the bounds of an OVMF descriptor, sealed blobs, HPKE messages, the SNP certificate table |
| `x0ne-infer/src/hostile_text_tests.rs` | signed notes, checkpoints, log proofs, Merkle proofs, NVIDIA's JWT, JWKS and claims, published JSON documents (references, measurements, model configurations, receipts), JSON schemas, chat requests, relay control lines, SSE streams |
| `x0ne-sdk/tests/hostile_bytes.rs` | the whole verdict of `attest::verify_quote` on a real quote, event log and collateral; OHTTP key configurations, sealed requests and chunked answers; binary HTTP |
| `x0ne-ohttp/tests/hostile_bytes.rs` | `application/ohttp-keys`, pinned key configurations, node sets, inner messages |
| `x0ne-engine-cloud/tests/hostile_bytes.rs` | the DNS answer of `myaddr`, the serial console, relay event lines, the provider's price list, durations and keys of the CLI |

The harness is `x0ne-sdk/tests/support/hostile.rs` (bytes and text) and
`hostile_json.rs` (JSON values). Each case is held to:

- no panic (caught, reported with the mutation that caused it), no hang (a
  watchdog aborts the process after 120 s on one case and reports cases over
  20 s), no single allocation beyond `max(64 x input, 1 MiB)` (a counting
  global allocator, per thread);
- a truncation is refused, for every prefix length where the format allows
  the statement, or what a cut input still yields is stated in the test;
- a signed object whose signed bytes changed does not verify; a mutated input
  that does verify gives the verdict of the intact one, field for field;
- what parses and has a serializer reads back the same.

A failing campaign lists one example per kind of finding, then panics.

### Running deeper

```sh
X0NE_FUZZ_ITERS=100 cargo test --workspace hostile -- --nocapture
X0NE_FUZZ_SEED=12345 X0NE_FUZZ_ITERS=100 cargo test -p x0ne-infer --lib hostile
```

`X0NE_FUZZ_ITERS` multiplies every sampled count; from 10 the sampled
exhaustive passes (one bit per signed byte, one length in N) become complete.
`X0NE_FUZZ_SEED` changes the sequence; the default is fixed, so `make ci`
runs the same cases every time. Each campaign prints its counts on standard
error. `make ci` does not forward these variables: a deep run uses the test
binaries directly, in a container without network.

### Limits

Mutation without coverage feedback reaches the first refusal of a parser
quickly and its deep branches slowly. A checksum or a signature in front of a
parser stops nearly every mutant there: the suites call the inner parsers
directly where they are reachable, and say where they are not. Nothing here
measures which lines the mutants reached; `make coverage` does, per crate.


## Coverage-guided targets

`cargo fuzz` (libFuzzer, through the `libfuzzer-sys` crate) drives twelve
targets with coverage feedback, AddressSanitizer on. This directory is a
workspace of its own: `fuzz/Cargo.lock` holds the root's crates at the root's
versions, plus `libfuzzer-sys`, `arbitrary` and `jobserver`; the root's lock
file, its `cargo deny` scope and `make ci` do not see it.

### The targets

Ranked by who can send the bytes. A target seals or frames what libFuzzer
writes when the bytes it aims at sit under a layer random bytes never pass
(AEAD, Binary HTTP), so the parsers behind it see chosen input too. Each
holds an oracle besides "no panic, no hang, no allocation over 2 GiB".

| Target | Who sends the bytes | Entry points | Held |
|---|---|---|---|
| `chat_request` | any caller of a server or of the relay, which checks the body with the same function | `serde_json`, `server::parse_chat_request`, `openai::models::served`, `generation_params`, the chat template of every architecture; an accepted `json_schema` fed the messages' bytes; `JsonSchema::compile` on a schema alone, then a text | the TD's `ChatRequest::asked` equals the SDK's `Asked::from_body` on the same body; the schema automaton never dead-ends, and a whole document of it is JSON |
| `sealed_request` | whoever reaches `POST /v2/e2e/chat`: the gateway's key is public, so the plaintext is chosen too | `e2e::Gateway::open`, `open_stream` (OHTTP, chunked OHTTP, Binary HTTP, the chat request's checks, `Date`), `ReplayGuard::admit`, the TD's `open_once` and `open_stream_once` on one memory, on the raw bytes of case 0 and on the sealed bytes of the other cases, then `parse_chat_request` on the opened body | the body that opens is the body sealed; an admitted `Date` writes back to itself; a request is admitted once; sealed bytes open on the TD's path, at their own `Date`, as they do without the memory, are held once they authenticate, and are refused as a replay when sent again, which leaves the memory as it was |
| `prompt_tokens` | any caller: the messages' text | every `Architecture::chat_prompt_with`, `prompt::encode` with a byte-level tokenizer that holds every template marker as a special token | the special ids are the template's markers, in order, and no more (a message cannot type a control token); the ids decode to the prompt |
| `attestation` | the relay or the TD's host, to the SDK, before any signature settles anything | `tdx_quote::{check_header, parse, verify}`, `pcs::verify_tdx_chain`, `ccel::{parse_with_end, replay}`, `snp_report::parse`, `snp::evidence_product`; `attest::verify_quote` on the run of 2026-10-18 with its quote, its event log or one of Intel's or Google's answers replaced | an event log that parses reads back the same through `ccel::encode`; evidence that changed is refused, or gives the intact verdict field for field, the PCK's fingerprint aside; a quote whose signed bytes changed is refused |
| `answer_stream` | whoever carries a streamed sealed answer; the TD for what is under the encryption | `sealed_stream::PendingStream::{push, finish}` (chunked OHTTP, Binary HTTP of indeterminate length, SSE, each event's JSON), the TD's `Framer` | a stream read in one piece and cut at offsets the input picks over its whole length gives the same deltas and the same end, or is refused both ways; a stream changed or cut on the wire is refused |
| `openpgp` | whoever serves a signed reference: the signature and the signed bytes; the keyring is the build's | `openpgp::Cert::parse`, `parse_strict`, `Cert::verify_detached` under the TEST keyring of `tests/archive_key/` | a signature that verifies names the intact signer and fails once the signed bytes change; a changed file fails under the intact signature; a keyring that verifies it holds the same two keys |
| `tlog` | whoever serves a reference and its proof; a log or a witness for the notes | `tlog::{parse_note, open_note, parse_checkpoint, parse_tlog_proof, parse_add_checkpoint}`, `NoteKey::parse`, `transparency::check_offline` under the Go fixtures' policy | Go's checkpoint with up to eight bytes replaced opens only while its text is intact, and Go's proof so edited shows the intact entry or nothing; any proof that verifies shows the policy's origin and witness and an index under its size; a changed file is shown by nothing; checkpoints, proofs without an extra line, witness requests and verifier keys read back the same |
| `ohttp_key_config` | a relay, a gateway or a directory the client does not trust | x0ne-sdk's `ohttp::KeyConfig::{parse, parse_any_suite}`; x0ne-ohttp's `PinnedConfig::{from_config, from_keys_media}`, `split_keys_media`, `NodeSet::verify`, `KeyPin::from_hex` | a configuration reads back the same and both SDK readers agree; only the pinned bytes match a pin, and a keys body gives a configuration only when it holds exactly one, whose bytes match the pin; a keys body joins back to itself; a node set holds two nodes or more, no repeated key ID, of the epoch asked or the next |
| `bhttp` | the holder of the OHTTP key: the TD for an answer, the client for a request | `bhttp::{Request, Response}::decode`, `bhttp::ResponseReader`, x0ne-ohttp's `message::{decode_request, decode_response}` | a request or response the SDK decodes reads back the same; a stream read in one piece and in two gives the same head and content, or is refused both ways |
| `sse` | the server whose stream the relay or the local client reads | `sse::SseReader::push`, `at_boundary`; the writers `sse::Chunks::content`, `error_event` | a stream gives the same events however it is cut, and is refused or not whatever the cut; what the writers write of a text up to 10 KiB reads back as one event holding the text |
| `relay_event` | the other end of the pipe between the cloud CLI and its relay | `relay::parse_cmd`, x0ne-engine-cloud's `proxy_link::parse_event`, `context::Handle::parse`, `remote_verify::parse_http_date`, `verify::parse_expected_measurement`, `snp::parse_expected_snp_measurement` | a `connect` command reads back the same; a handle has one spelling |
| `documents` | whoever serves a reference or model files; the engine that answered for a receipt | every reader of `hostile_text_tests.rs`'s `read_as_every_document` (`reference::parse`, `snp_reference::parse`, `measurements::parse`, model configurations, model keys, shard indexes, the cloud configuration, pin files, the catalog); `receipt::verify_signed`, `verify_signed_payload` | a receipt that verifies against the intact payload reads as the intact one, its signature aside; the intact receipt with up to eight bytes replaced verifies only while it reads as the intact one, its signature aside; a payload that verifies under the intact receipt is the intact payload |

Not targets: model files and their tokenizer's JSON (the operator's, pinned by
digest in cloud mode); requests the relay authenticates (`/v2/key`,
`/v2/model-key`), though `documents` reads their bodies. The formats of the
hostile-bytes table above that no target reaches (NVIDIA's JWT, JWKS, claims
and NRAS leaves, OCSP, TDVF and OVMF images, Google's launch endorsement
alone, the SNP chain, policy and certificate table, sealed blobs, the serial
console, the DNS answer, the price list and the durations and keys of the
cloud CLI) are held by those suites only.

### Seeds

`corpus/<target>/`, a few files each, taken from the repository: the
conversations of `x0ne-infer/tests/arch/chat_templates.json` as request bodies
and as prompts, the request fields of `docs/api.md`, schemas of
`x0ne-infer/src/json_schema.rs`'s unit tests, the run's quote and event
log (`x0ne-infer/tests/run_fixtures/`), `pcs_live/quote.dat`, the collateral
of `pcs_live/2026-10-22/`, the SEV-SNP report and VCEK of `tests/snp/`, SSE
events and a refusal in OpenAI's shape; for the seven later targets,
the keyrings and signatures of `tests/archive_key/`, the notes, proofs and
logged files of `tests/tlog/go/` and `tests/tlog/tessera/`, RFC 9458's key
configuration, Binary HTTP messages as `encode` writes them, the SSE stream,
relay lines and texts of `hostile_text_tests.rs`, and the JSON documents it
reads, each a fixture behind its case byte; for the cases of `documents` and
`tlog` that edit an intact receipt, checkpoint or proof, the case byte with
no edit or with one. The first byte of a seed
picks the target's case (in `prompt_tokens`, the architecture and a default
system message), as the comment at the top of each target says.

### Running

From the repository's root, with network once for the toolchain and the tool:

```sh
rustup toolchain install nightly-2026-11-01 --profile minimal
cargo +nightly-2026-11-01 install cargo-fuzz --version 0.13.2 --locked
cargo +nightly-2026-11-01 fuzz build
cargo +nightly-2026-11-01 fuzz run chat_request -- -max_total_time=600 \
  -max_len=16384 -rss_limit_mb=2048 -malloc_limit_mb=2048
```

The longest inputs, as the workflow passes them: `chat_request` and
`prompt_tokens` 16384, `sealed_request` 65536, `attestation` 40000,
`answer_stream` 32768; for the targets the workflow does not run yet,
`relay_event` 4096, `openpgp`, `tlog` and `ohttp_key_config` 8192, `bhttp`,
`sse` and `documents` 16384. Without network: `cargo vendor --versioned-dirs` in
`fuzz/`, its output as `$CARGO_HOME/config.toml`, `CARGO_NET_OFFLINE=true`.

A finding is written to `fuzz/artifacts/<target>/`. Replay it with
`cargo +nightly-2026-11-01 fuzz run <target> <file>`, shrink it with
`cargo +nightly-2026-11-01 fuzz tmin <target> <file>`; it becomes a unit test
of the crate it concerns, red before its fix, as for the hostile-bytes suites.

The workflow runs the first five targets 2 minutes on each pull request and
push to `main`, 30 minutes every night, and uploads the input of a failure;
its matrix does not list the seven later ones yet, which run by hand.
