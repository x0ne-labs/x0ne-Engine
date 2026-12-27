# Changelog

Dates are when the change landed. 0.2.0-beta.1 is the first version number;
the first non-beta tag will freeze the receipt protocol below.

## Unreleased

### Added

- Tool calls for the five Qwen3 models (2026-12-24): the TD reads OpenAI's
  `tools`, and the relay and x0ne-proxy give OpenAI's `tool_calls`. The TD signs
  the text the model wrote; the calls are read in it once its receipt verified,
  by one reader, `x0ne_sdk::tool_calls`. Nothing here runs a tool. Tested on a
  simulated TD with scripted answers, and the reader on answers that Qwen3-8B
  wrote outside this engine. It loses some calls whose code holds an apostrophe
  ([docs/limitations.md](docs/limitations.md#qwen3-8b-often-breaks-an-apostrophe-in-code)).
  See [docs/api.md](docs/api.md#tool-calls).
- `x0ne_sdk::receipt::Checked::opens_prompt` says whether an answer's receipt,
  whole or streamed, commits to a given prompt (2026-12-25): the text the model
  read, after its chat template, tools included. The SDK does not write that
  text from a request yet.
- The TD signs a usage record for a sealed stream too (2026-12-23). A chunked
  request sent with `x0ne-usage-reference` was refused. It now gets the same
  chunks at the same times, each in a frame, and the signed record in a frame
  just before the last chunk (`application/vnd.x0ne.sealed-stream.v1`,
  `x0ne-sdk/src/metered.rs`). A stream that ends without a receipt carries a
  zero record of the same size. Without the header, a stream does not change
  by a byte
  (`e2e_stream::tests::a_stream_without_a_reference_is_byte_for_byte_the_one_of_2026_12_23`).
  The relay carries the header and the frames as they come, stops the
  session (65) on a stream of the type that was not asked for, and bounds a
  metered one by its frames.
- `x0ne-sdk` asks for that stream and reads it (2026-12-25).
  `Client::seal_chat_stream_metered` seals the caller's usage reference inside
  the question. `PendingStream::finish` then gives the answer only with the
  usage record of that answer, checked, and returns its token counts in
  `StreamAnswer::record`. A record that is missing or does not check is an
  error, not a warning. The C ABI takes `reference_hex` at op 6 and
  `media_type` at op 7, and gives `usage` at op 8; in JavaScript,
  `chatStream(body, onDelta, { reference })`. A stream asked without a
  reference is read as before. In Rust, `StreamAnswer` has two new fields,
  `record` and `x0ne` (the receipt as the TD sent it, once checked), and
  `E2eError` a new variant, `Usage`. Tested on a simulated TD, not on TDX
  hardware. See
  [docs/sdk-e2e.md](docs/sdk-e2e.md#the-usage-record-for-a-carrier-that-bills).
- x0ne-proxy can read that stream and give an answer as it is written
  (2026-12-25). It is off in this version: x0ne-cvm 0.2.17, the image it pins,
  does not sign the record it needs. So `stream=True` still gives the whole
  answer once verified. Tested on a simulated node with TEST keys.
- x0ne-proxy takes a node that serves several requests in one step, if the
  node groups them by a secret sealed inside each request (the scope
  `sealed_caller`) (2026-12-25). x0ne-proxy draws the secret: 32 random bytes
  for each start of a node, kept in memory, never written or logged. It
  refused every node that batches; it still refuses any other kind of batch,
  unless told to take the one below.
  No node of x0ne's service groups requests by that secret with this version.
  Tested on a simulated node. See
  [x0ne-proxy/README.md](x0ne-proxy/README.md#a-node-that-serves-several-requests-at-once).
- A session config's `batch` can name the scope `across_callers`
  (2026-12-26): one step may then hold the sealed requests of different
  callers. It is off by default, and allowed for Qwen3 32B only, 4 callers at
  a time. The relay asks for it with `--session-batch` and
  `--across-callers`. Every request must carry a sealed batch secret (a
  request without one, `/v1` included, gets a 400), and one secret holds a
  quarter of the lanes at most. A turn's times are computed from lengths and
  counts alone. Every receipt signs `requests_batched_across_clients: true`
  and `requests_batched_within_client: true`.
  x0ne-sdk and x0ne-proxy refuse such a TD unless told to take it
  (`Policy::across_callers`, a new field; `across_callers` in the C ABI's
  policy; `--accept-across-callers`), and then refuse an answer whose receipt
  does not sign both. Between callers the separation is software, not
  hardware. Tested on simulated TDs, then on 2026-12-26 on an H100 in
  confidential mode in a TDX VM, with simulated attestation. See
  [docs/limitations.md](docs/limitations.md#a-step-may-hold-several-callers-requests).
- `x0ne chat` and `x0ne proxy` start x0ne-proxy, which `install.sh` puts next
  to `x0ne` (2026-12-24). `x0ne chat` serves a chat page for a browser on this
  machine, and the API; `x0ne proxy` serves the API alone. When the default
  key file is missing, `x0ne` asks for your API key on the terminal, does not
  show it, and saves it in that file, of mode 600. With `--key-file`, it does
  not ask. The pins come with the release. See
  [docs/install.md](docs/install.md).
- The images and the models a service may answer with, as one signed document
  that its clients can follow from one image to the next, in `x0ne-sdk`
  (`pins`) and `x0ne-engine-tlog` (`check-service-pins`,
  `check-signed-service-pins`, `append-service-pins`, `verify-service-pins`)
  (2026-12-24). The transparency log names each document, so a client knows
  which one is the last in the log it read. A document is logged only while the signed
  reference of each of its images is there to be served. x0ne's log names none
  yet.
- x0ne proxy follows a service (2026-12-24): with `--follow <service>` in the
  place of `--pins`, it accepts the images and the models of the service's last
  document in the log, as of its last reading. It reads the log at its start and each
  day at least, takes the next document without a restart, forgets the key of
  a node whose image is withdrawn, and refuses every question once its last
  reading of the log is of a checkpoint more than three days old. When
  the gateway answers a reading of the log with HTTP 429 or 503, the next one
  comes 60 to 90 seconds later. Tested against a gateway double with TEST keys, not against
  `inference.x0ne.co`. With `--pins`, you still choose the image and the
  model's digest yourself.

### Changed

- In a session batch, off by default, a short question that has a lane no
  longer waits until the long documents before it are read (2026-12-23). The
  prompts are read chunk by chunk, in turn: the one with the fewest chunks
  left, then the oldest. A question still waits for a free lane. The price: the
  first text of a long document comes later. Seen on an H100 in a confidential
  VM, in a bench of concurrent requests with `qwen3:8b`.
- `gpt-oss:120b` and `gpt-oss:20b`: x0ne Core captures the decode step once, at
  load, and replays it for each token, in place of 563 launches from the host
  on the 120b (2026-12-23). The kernels, their order and the results compared
  are the same.
- x0ne proxy asks the gateway for the log's consistency proof when the log has
  grown past the checkpoint it kept, or past the one its pins show
  (2026-12-24). With `--log-memory-dir`, a new image takes one start on its
  pins, and a proof refreshed after another image was logged is taken. The
  proof is asked without the API key and verified by the same verifier; a
  proof that is absent, false or of another size leaves the refusal and the
  memory as they were. A log gone back or forked is still refused.
- x0ne proxy asks the gateway for a log proof when the one its pins show is
  behind the checkpoint it kept (2026-12-24), as after a run that took a
  fresher one: with `--log-memory-dir`, the next start on the same pins is not
  refused for it. The gateway's copy must extend both.
- x0ne proxy asks the gateway once more, one to three seconds later, for a
  log proof or a consistency proof when the first answer is HTTP 429 or 503
  (2026-12-24).
- x0ne proxy uses a `consistency_file` only where the log has grown past the
  checkpoint it kept (2026-12-24). Left in the pins, the file refused every
  question and every start after the one it served. A log that grew is still
  refused without the proof, or with one that is false or of another size; a
  log gone back or forked is still refused.
- Two refusals of x0ne proxy now say what to check (2026-12-24). Log proof too
  old: check this machine's clock, and whether x0ne-proxy refused a newer proof
  from the gateway. Node's image not verified: sending the question again is
  unlikely to help.
- x0ne proxy no longer says that the node runs another image each time the
  check of the node's image fails (2026-12-24). The refusal now begins
  `x0ne-proxy could not verify that the node runs the image your pins name`:
  a boot log that does not read, or Google's firmware evidence when it is
  missing, is refused at that step too. `x0ne` quotes the same words.
- `proxy-pins.py` says `Update each older checkpoint first`, in the place of
  `Two starts`, when a model is kept at another size than the proof's
  (2026-12-24), and names each such size.
- `gpt-oss:20b` and `gpt-oss:120b` are served within 8192 tokens of context, the
  prompt and the completion together, 2048 before (`core_backend::GPT_OSS_CONTEXT`,
  2026-12-23). A prompt of 8192 tokens or more is a 413, and
  `--gpt-oss-prefill-chunk` takes 1 to 8192. Run at that length on an H100 in
  confidential computing mode on 2026-12-25, with this server's copy of x0ne
  Core; [docs/models.md](docs/models.md) says what went through HTTP there. The
  same question at temperature 0 can get another text than 0.2.0-beta.10 gave:
  the attention of a step is split in more parts for the longer context.
- `make run-fixtures` refuses a `RUN_DATE` that is not the day on which the
  run's relay verified the TD, as the run's document says it, and judges the
  certificate of Google's endorsement at that second (2026-12-24). It took the
  day it was given.
- A detached OpenPGP signature is refused when the length of one of its numbers
  is not that of its value (RFC 9580, section 3.2) (2026-12-24). A few other
  lengths were read as the same signature, over the same signed bytes.

### Fixed

- SDK: a streamed answer with exactly 64 header fields, the most a head may
  hold, was refused when a chunk of the stream ended right after the last
  one (`bhttp::ResponseReader`). It now reads the same wherever the stream
  is cut; a 65th field is refused as before. Found by the nightly fuzzing.
- x0ne proxy's README: the example for the openai Python package no longer
  imports `httpx`, which is missing beside openai 3.26.1
  (`ModuleNotFoundError`, seen on 2026-12-24). It takes
  `DefaultHttpxClient` from the openai package itself, and ran that day with
  openai 3.26.1 against a development build of the proxy and a simulated node.
- `x0ne-infer` sends an NVIDIA API key over plain http to a loopback address
  alone, and over https to any other. With
  `--nras-key-file` and an `--nras-url` that starts with `http://`, the key
  left in clear; the call is now refused before it leaves, unless the host is a
  loopback address. The default URL is https, and the image passes no other.

## 0.2.0-beta.10 — 2026-12-24

In short, before the detail below:

- Update if you run the relay of `x0ne cloud`, or build a program with
  `x0ne-sdk`: this version has a security fix that 0.2.0-beta.9 and the
  versions before it do not have.
- New: x0ne proxy, a preview. It is an OpenAI-compatible API on your own
  machine, for x0ne's hosted models: it checks the server, encrypts each
  question, and checks each answer before you see it. The build we tried has
  served one request on real hardware so far (2026-12-23).
- New models: `gpt-oss:20b` and `gpt-oss:120b`. Both return whole answers,
  one at a time, and the question and the answer share 2048 tokens.
  `gpt-oss:120b` fails two of its quality checks, and each of its receipts
  says so.
- The installer stops when another program's `x0ne` is in its way, unless you
  pass `--replace-x0ne`.
- Still missing: x0ne Engine is not end-to-end confidential yet, and
  `x0ne cloud` cannot start a session yet, since no VM image is published:
  [what is left](https://github.com/x0ne-labs/x0ne-Engine/blob/main/docs/limitations.md#what-is-left-in-full).
- Install, or check the files by hand:
  [docs/install.md](https://github.com/x0ne-labs/x0ne-Engine/blob/main/docs/install.md).

### Security

- A security fix in the relay (`x0ne cloud`) and in `x0ne-sdk`, 2026-12-22.
  0.2.0-beta.9 and the versions before it do not have it: update the relay,
  and build again what builds in the SDK.
- `SECURITY.md` sums up the known flaws of the Linux kernel and of NVIDIA's
  kernel driver in the VM images up to x0ne-cvm 0.2.15, and names the main
  ones. This is read from the code and the records: nothing was tried
  (2026-12-22 and 2026-12-23). x0ne-cvm 0.2.17 runs the versions that fix
  the flaws `SECURITY.md` names: linux 6.12.122-1 and NVIDIA's driver
  595.112.13.

### Added

- x0ne proxy, `x0ne-proxy/`, a preview, is released with x0ne Engine from this
  version on: the OpenAI-compatible API that runs on the caller's machine,
  verifies the node with `x0ne-sdk`, seals each question and checks each
  answer. It is a crate of this workspace, under Apache-2.0, built on the
  `x0ne-sdk` next to it rather than a copy. Its chat page is served only with
  `--chat`; the page's "send again" sends a call that got no answer again
  under the same `Idempotency-Key`, so it is billed once at most. The release
  holds an archive for `x86_64-unknown-linux-musl` (one static binary, its
  README, its pins and its licenses), a debug archive and an SBOM, listed in
  the release's `SHA256SUMS` with x0ne Engine's files. The release workflow
  builds it with `scripts/proxy-release.sh`: twice, in two directories,
  refused unless the two binaries are the same bytes. `make ci` runs its tests
  without and with `dev-node` (step `test-proxy`). `x0ne-proxy/README.md`,
  "What it does not do", lists its limits.
- gpt-oss, served by x0ne Core one answer at a time, in harmony
  (2026-12-19 and 2026-12-20). Engine reads the family `gpt_oss`
  (`x0ne-infer/src/arch.rs`): the decoder view of its config, the experts
  in MXFP4 alone, YaRN without the rounding of its correction range
  (`truncate` false), sliding and full layers as `layer_types` says,
  harmony's four markers as its control markers and its three tokens of end
  (`x0ne-infer/src/harmony.rs`). The catalog pins `gpt-oss:20b`:
  openai/gpt-oss-20b at 6cee5e81, six served files and its LICENSE, served
  digest 3d675142eb55; and `gpt-oss:120b`: openai/gpt-oss-120b at
  b5c939de, 18 served files and its LICENSE, served digest b5f2242d4341,
  its tokenizer.json the 20b's byte for byte; each file's size and sha256
  measured. `--backend core` serves the family one answer at a time,
  whole answers: Engine's decode loop drives x0ne Core's gpt-oss session
  (`x0ne-infer/src/core_backend/gpt_oss.rs`), within 2048 tokens of
  context, the prompt and the completion together
  (`core_backend::GPT_OSS_CONTEXT`): a prompt of 2048 tokens or more is a
  413, and a completion stops where the two fill 2048, whatever context the
  engine's adapter prepared for (`harmony::generate`); the signer refuses
  channels past it. The bound was set when x0ne Core fed a prompt one
  position per step, and kept with the passes below. Both batches refuse the family, by name. The TD's server writes
  harmony's prompt, with the reasoning effort asked and the UTC day of the
  signed start, and splits the answer by channel into `reasoning_content`
  and `content`, each committed in the receipt (`docs/api.md`). Candle
  builds none. Cloud mode takes both entries, their digests pinned
  (`registry::catalog::Entry::cloud_refusal`); the relay refuses a session
  batch for the family with 96 before its config, so before any VM, as it
  asks every session now of the engine its config names (`relay.rs`,
  `engine_takes`). gpt-oss-20b was served on a local RTX 5090, from the
  catalog's files to an answer through the TD's server (2026-12-20, then
  within 8192 tokens of context: `x0ne-infer/src/gpt_oss_core_tests.rs`).
  No run of either model in x0ne's own VM image is recorded here. gpt-oss-120b, whose weights do not fit
  that card, ran on one H100 on 2026-12-20, in a VM that is not x0ne's
  image, from files a test kit fetched; x0ne Core's quality gate of it is
  red there on two values (`docs/limitations.md`).

- `--gpt-oss-prefill-chunk <n>`: x0ne Core feeds a gpt-oss prompt in passes
  of n positions, 1 to the 2048 tokens served, the same for every request,
  each position with the bits one position per step gives; 128 unless typed
  (`core_backend::GPT_OSS_PREFILL_CHUNK`). Out of range
  or not a number, the server stops at start-up (exit 2). `/v2/ready` and the relay's
  status report it as `prefill_chunk`. The copy of x0ne Core under
  `x0ne-core/` follows: its gpt-oss engine prefills by passes of rows, each
  row the decode's bits (`x0ne-core/PROVENANCE.md`).

- Each gpt-oss entry of the catalog lists its release's `USAGE_POLICY`,
  OpenAI's usage policy for the model, beside its `LICENSE` (2026-12-21):
  downloaded with the model, outside the served digest, read by nothing
  (`registry::catalog::Entry::served_files`).

- gpt-oss is held to the catalog at every start (2026-12-22): the loader
  refuses a served digest the catalog does not pin for the family, before
  its weights are loaded, `--model-dir` included; weights sealed by their
  owner are refused by name with exit 96, at the relay before any VM and in
  the TD. The relay refuses its caller-sealed stream before anything leaves,
  and `/v2/ready` says `"streaming": false`. The signer refuses one text
  under a digest of gpt-oss: its receipt commits to each channel. It takes the
  channels only as Engine's own decode loop gave them (`harmony::Answer`,
  which nothing else builds), under the token counts of that loop, so that an
  answer that stopped short or was refused cannot be signed, nor one counted
  otherwise, and it signs no reasoning effort beside a text, whatever
  the model, nor beside channels under a digest that is not gpt-oss's, nor
  one the committed prompt does not name. A server refuses, before the model
  runs, a model under one of gpt-oss's digests that does not speak harmony,
  one that speaks it under another digest or under a name that is not its
  files', and one that batches the requests
  of several clients. The split wipes the ids of each run it decodes, as the decode
  loop wipes its own.
- `model_reservation`, a signed field of the receipts of `gpt-oss:120b`
  alone (2026-12-22): the reservation its catalog entry states, the quality
  gate it is served with red, on which prompts, the values against their
  thresholds. A receipt of the model without it is not signed; every other
  model's signed bytes are unchanged. The `x0ne-sdk` of 0.2.0-beta.9 accepts
  such a receipt without a warning, its `receipt::verify_signed` refuses it
  (`docs/api.md`).

- `x0ne code` finds the `x0ne-code` of `~/.local/bin` (2026-12-23), where
  x0ne Harness installs it, when `x0ne` was installed by `install.sh` and
  its own directory, `~/.local/lib/x0ne/<version>`, has none. The place is
  read from the file `x0ne` runs from, not from `$HOME` or `$PATH`, for
  `x0ne-code` alone and under the checks of the first one: a regular file,
  an ELF program for this processor, that group and others cannot write, in
  a directory they cannot write. `x0ne` of the Debian package looks in its
  own directory only: run `x0ne-code` by its name there.

### Changed

- The README opens on a command that needs no install and no GPU, the check of
  a recorded proof, then gives the block that verifies the installer
  (2026-12-23). The one-line command, which trusts GitHub's HTTPS and not the
  release key, is in `docs/install.md` alone. `docs/BRANCHING.md` no longer
  says that `main` requires checks: GitHub requires none today.
- **install.sh leaves other programs in place by default** (2026-12-23). A file
  or a link named `x0ne`, `x0ne-engine` or `x0ne-engine-proxy` in
  `~/.local/bin` was replaced, whatever had put it there: x0ne Harness 0.2.0
  installs a command `x0ne` in that directory. The install now replaces a link
  that one of its own installs made, of 0.2.0-beta.8 and 0.2.0-beta.9
  included, without a question. Anything else there is refused before anything
  is written, and named; `--replace-x0ne` replaces another's `x0ne`, and no
  other name. The files that 0.2.0-beta.7 copied there are refused alike, to
  remove by hand (`docs/install.md`).

- The cloud TD sizes its quote buckets on the lanes of its config's batch
  (2026-12-19). Its limits were sized on a chat queue of 8 that the cloud
  TD no longer keeps (2026-11-23, below): at each of its two gates, the
  session quotes' and the key documents', 8 requests waiting behind the
  quote in flight and 10 quotes back to back, then one a second, whatever
  the batch. The relay opens a connection to the TD for each request in
  flight, each attested by a session quote of its own, so the first wave of
  a batch wider than that bucket waited: of 16 first requests sent at once
  to a TD of a session batch of 32 lanes, the TD turned 4 session quotes
  away (5 in one pass of six on the RTX 5090), the late requests reached
  it one a second and missed the steps of the first ones (RTX 5090 on
  2026-12-18, H100 on 2026-12-19, `bench_tests::gpu::served_waves`). A TD
  whose batch has more than 8 lanes or slots now holds two quotes more than
  its lanes in the bucket of each gate, 34 at most: the relay gives a TD 32
  lanes at most, a session batch has no more, and a blind batch's slots
  count for no more. Each gate keeps a line of its own. 8 session quotes
  wait, whatever the lanes: the relay asks one at a time, and the TD's own
  quotes (the document's refresh, the model owner's recipient quote) wait
  in that line, behind 8 at most as before. As many key documents wait as
  the TD has lanes, 32 at most: the callers behind the lanes ask theirs at
  once. A TD without a batch, or of 8 lanes at most, keeps 8 and 10 at both
  gates. The refill of one quote a second, the one quote of a connection
  and the wait of 10 s do not move. What it costs: a client that passed
  mutual TLS finds 34 quotes in each gate's bucket where it found 10,
  still taken one at a time, and a bucket refills while they run: over any
  t seconds a gate takes at most its bucket and t quotes more (34 + t at
  32 lanes, t rounded down), one a second once the bucket is spent, as
  before.
  From full buckets, quotes of 75 ms one after the other are 36 at one gate
  before one is turned away, 2.7 s of quoting, where they were 10 (0.75 s),
  and 39 + 39 at both gates in turn, 5.85 s, where they were 11 + 11
  (1.65 s); quotes of 39 ms are 35 (1.365 s) where they were 10 (0.39 s),
  and 36 + 36 (2.808 s) where they were 10 + 10 (0.78 s) (x0ne's
  measurements on GCP TDX: a raw quote in 39 to 41 ms on 2026-12-18, a
  session quote in 66 to 75 ms on 2026-10-27;
  `cloud_serve::tests::the_quotes_a_gate_takes_back_to_back_at_its_refill_of_a_second`,
  on a clock the test sets). Both gates take their quotes under one lock,
  which new sessions, key documents and the model owner's recipient quote
  wait for, and the document's refresh waits behind the session gate's
  line; a key document's NRAS call is made once its place in the line is
  given back (`x0ne-infer/THREAT_MODEL.md`). The
  limits come from the config's batch alone: no flag and no variable moves
  them, and a state is built on none past that ceiling
  (`GateLimits::for_lanes`, `CloudState::new`;
  `tests/cloud_source_sweep.rs`). In the lab, the first questions of 16
  callers of a session batch of 32 lanes, sent at once: 15 session quotes,
  none turned away, every answer's head within a second, the 16 in one
  step of the batch (`cloud_e2e_tests::served_load`); and each gate of a TD
  of 32 lanes driven to its first 503, after 8 session quotes waiting and
  after 32 key documents waiting (`cloud_e2e_tests`).
- An error repeats no field name the caller made up, on any model
  (2026-12-22): it names the object the field was in and what that object
  takes, where it quoted up to 64 bytes of the name; a body that is not JSON
  is refused with the line and column alone, and one of the wrong shape
  without the value found. OpenAI's own fields are still
  named (`logprobs: not supported by this server ...`), as are the words of
  `response_format` where they do not belong, and the status codes
  do not move. A `response_format` schema's error gives the path of the
  subschema in JSON Schema's words and positions (`schema.properties[0].items`),
  no property name; a role that Ministral 3's template refuses and a `Host`
  the relay does not answer to get fixed sentences. Every keyword of JSON
  Schema draft-07, 2019-09 and 2020-12 that the mask does not hold is refused
  by its name, as before the change above (`contentEncoding`, `$dynamicRef`
  and ten others had lost theirs).
- A server repeats no formatted diagnostic of a model that failed and no
  panic's payload, however it is entered (2026-12-23). The 500 of a failed
  generation, the `detail` of `/v2/ready` for a model that did not load and
  the lines the two batches write in the log when they stop give a sentence
  fixed in the program, a text its author vouches for (`backend::Disclosed`)
  or the GPU error of the x0ne Core that serves; of any other error they say
  that its message is withheld. The 400 given for a conversation or a schema
  that the model does not take (`backend::ChatRefused`,
  `backend::JsonSchemaUnsupported`) still has the words of the model's code,
  for the caller alone: those of this repository are fixed sentences.
  `/attestation` answers that the quote's task failed, where a
  source that panicked had its payload in the answer. Every public function
  of `server`, `cloud_serve`, `local_api` and `e2e_gateway` that serves a
  request withholds the payload of a panic before anything else, where
  `server::isolate_panics` alone did: a program that serves a model of its
  own through the library is held to what `x0ne-infer` does at its start.
- The copy of x0ne Core gains its gpt-oss engine (2026-12-19;
  fingerprint 7b33bc0e19fa since 2026-12-22, `x0ne-core/PROVENANCE.md`):
  three new files, its kernels (`kernels/cuda/gpt_oss.cu`), its
  reader of the config and of the checkpoint's tensor set
  (`runtime/src/gpt_oss.rs`, the experts in MXFP4) and its engine
  (`runtime/src/gpt_oss_engine.rs`), which has a session a decode loop can
  drive and zeroes and checks every client region of its arena; eight files
  that gain its entry points, and `runtime/src/arena.rs`, which lists the
  client regions that are not zero. `x0ne-infer` serves gpt-oss through
  that session (above). The code of the engines that served before does
  not change, two things aside: the shape check of Ministral 3's K/V write
  hands its second half to a function the gpt-oss write shares, with the
  same checks in the same order, and every engine's load asks the cubin for
  the 15 gpt-oss kernels too, so the kernel set `x0ne-infer` prints at load
  changes with the copy. The CPU reference written here (`x0ne-core/oracle`)
  holds none of the gpt-oss kernels, and none of the two batches':
  `x0ne-core/PROVENANCE.md`, `docs/models.md` and the header of
  `scripts/core-gpu.sh` said "every kernel" and now say which. `x0ne-infer`
  prints the new fingerprint when it loads a model.
- The copy of x0ne Core takes its bounds of two gpt-oss sizes (2026-12-22):
  a cache row's width and an MXFP4 tensor's bytes past 32 bits are an error
  before any launch. No kernel changes, and no model of the catalog comes
  near either size.
- The release workflow refuses a tag whose tree does not hold the values of
  its VM image: the measurements file of the version and x0ne proxy's pins of
  the same image (`ci/release-values.py`).
- The evidence of a GPU is sent to NVIDIA's NRAS for claims 4.0
  (2026-12-23), by the TD (`x0ne-infer/src/nras_client.rs`) and by x0ne-sdk
  (`x0ne-sdk/src/attest.rs`), which each asked for 3.0. The image x0ne-cvm
  0.2.16, driver 595.112.13, stopped at start on an H100 that day with code
  65. The same day NRAS judged one evidence of an H100 with that driver
  twice: in 3.0 a negative token with error 4024, in 4.0 a positive one.
  Both requests now name one constant, `nras::CLAIMS_VERSION`, and
  `tests/cloud_source_sweep.rs` holds every source to it. An x0ne-sdk
  already distributed still asks for 3.0: it gets no positive verdict on a
  TD with that driver when it asks NRAS itself.
- The check of NRAS's answer (`x0ne-infer/src/nras.rs`: the TD's, the
  relay's and x0ne-sdk's) requires more of each per-GPU token (2026-12-23):
  that it name the claims version asked for
  (`x-nvidia-gpu-claims-version`, "4.0"), and that three claims nothing here
  read be true: the GPU's certificate chain matches the firmware it
  reports (`x-nvidia-gpu-attestation-report-cert-chain-fwid-match`), and the
  driver and VBIOS reference manifests are of the versions it runs
  (`x-nvidia-gpu-driver-rim-version-match`,
  `x-nvidia-gpu-vbios-rim-version-match`). A token in 3.0 names no version:
  a relay or an x0ne-sdk with this check no longer accepts the GPU of a TD
  whose image asks for 3.0, x0ne-cvm 0.2.16 and before. Every claim required
  before still is.
- x0ne proxy holds a node to that check: a node whose image is before
  x0ne-cvm 0.2.17 carries claims 3.0, and the proxy refuses it before the
  question is sealed. The refusal has a sentence of its own,
  which says that the node runs an older image or that the proxy is out of
  date (2026-12-23, `x0ne-proxy/tests/nvidia_claims.rs`).
- x0ne proxy's pins are those of image x0ne-cvm 0.2.17
  (`x0ne-proxy/pins/x0ne-cvm-0.2.17/`), as x0ne's chat page served them on
  2026-12-23, for `gpt-oss:120b`, `ministral3:14b`, `qwen3:14b`, `qwen3:32b`
  and `qwen3:8b`. The pins of 0.2.14 and 0.2.15 are test data
  (`x0ne-proxy/tests/pins/`), and the release's archive does not hold them.
- Three refusals of x0ne proxy say what to do, before the detail and its
  code (2026-12-23): the node does not verify against the pinned image; the
  pins' log proof is too old while the proxy runs, and when it starts. What
  is refused is the same.
- x0ne proxy with `--log-memory-dir` takes a new image in two starts, for
  the models whose checkpoints it keeps at one size (2026-12-24). The log has grown past the checkpoint it kept, and it refuses
  to start without the log's consistency proof. `proxy-pins.py` takes that
  proof (`--consistency`, with `--log-memory-dir`) and writes `pins-once.toml`
  beside `pins.toml`: one start on the first, which refuses every question,
  then the second. `x0ne-proxy/README.md`, "The pins", gives the commands;
  `x0ne-proxy/tests/release_pins.rs` holds them on the pins of 0.2.15 and
  0.2.17 and the log's own proof. The release archive holds `proxy-pins.py`:
  nothing else of the repository is needed to pin another image.
- `make run-fixtures` takes the run of an image whose reference pins RTMR0
  (`gce-endorsed`, the only policy the relay takes since 2026-10-31): with
  `RUN_FIRMWARE` and `RUN_ENDORSEMENT`, Google's firmware binary and its
  endorsement as files, it makes the relay's own checks of both before
  RTMR0, and refuses without them (2026-12-23).
- `measurements/0.2.0-beta.10.json` names the RTMR1 and RTMR2 of x0ne-cvm 0.2.17
  (disk tar `2966a355…`), written by `make run-fixtures` from its run of
  2026-12-23. It is the first with release provenance: a release build of
  `x0ne-infer` pins it by default instead of refusing to start (87).
- When NRAS puts an error in a token, the failure's message ends with its
  code, `(NRAS error 4024)`: four digits and none of the text beside it. No
  verdict depends on the code (2026-12-23).

## 0.2.0-beta.9 — 2026-12-18

### Security

- **install.sh, where another account of the machine could choose what it
  ran or wrote** (2026-12-11 to 2026-12-13). The install.sh of 0.2.0-beta.8
  trusted the paths it was given past the moment it checked them. It checked
  that the binaries' directory was the user's, but looked at no directory
  above it, and named it by its path again at each later copy, run
  (`--version`, `--help`) and rename: an account that can write a directory
  above it that is not sticky could rename the directory away between the
  checks and the run, plant a tree of the same names, and have its own
  `x0ne-engine` run with the installing user's rights, though the release
  had passed its signature and checksum. It extracted the verified archive
  in the directory `mktemp` made in `TMPDIR`, which it never checked, and
  copied the binaries from there: with `TMPDIR` under a directory another
  account can write, or reached through a link such an account can make
  lead elsewhere, that account could have its own archive extracted, or its
  own programs copied and run. It read where `X0NE_ENGINE_INSTALL_DIR` led to
  compute the commands' links, then named the directory again when it
  renamed each link into it: through a link another account can redirect,
  that account could make it lead to the binaries' directory in between,
  and the installer replaced the verified binaries by its own links, which
  lead out of the user's tree, and ran one (replayed against 0.2.0-beta.8's
  script: the other account's program runs when the commands go three
  directories below the one that holds the binaries' directory; from two,
  GNU mv stops the rename and the install only fails). And it ran `curl`,
  `tar`, `cp`, `mv` and the rest from the `PATH` it was given, a relative
  directory in which names another directory once the script has changed
  directory, and its curl read `~/.curlrc`. Each needed such a
  `X0NE_ENGINE_BINARIES_DIR`, `X0NE_ENGINE_INSTALL_DIR`, `HOME`, `TMPDIR` or
  `PATH`, an account of the same machine, not the network; the defaults are
  not exposed on a standard system. Four rounds of fixes closed each case
  found, and each audit that followed found new ones in the code that
  followed directories and links of the user's choosing; two more found
  others in the code that tried to prove safe a directory its group can
  write, and in what removed a directory with all it holds. So install.sh
  is minimal now
  (decided on 2026-12-12 and 2026-12-13): it installs to
  `~/.local/lib/x0ne/v<version>` and `~/.local/bin` only, and reads no
  variable that names a directory (`X0NE_ENGINE_INSTALL_DIR`,
  `X0NE_ENGINE_BINARIES_DIR` and `TMPDIR` are ignored). Before any request it
  has the system resolve `HOME` (`cd -P`, `pwd -P`) and names every
  directory by that path from then on. Each directory from `/` down to it
  must be root's or the user's, searchable, with no write permission for
  its group or for others unless it is root's and sticky; `HOME` the
  user's, with none; `~/.local`, `~/.local/lib`, `~/.local/lib/x0ne` and
  `~/.local/bin` the user's, and directories, not links: one of those four
  that its group or others can write is given `chmod go-w` (under an ACL,
  that takes the `w` from its mask too), which the script says in one
  line, and read again. No group's members are counted and no ACL is read:
  an account taken out of a group keeps it in the sessions it has open,
  and an `ls` built without ACL support marks none. `~/.local/bin` one
  directory with `~/.local/lib/x0ne` or a directory in it is refused. No
  other account can then change what those paths name between a check and
  a use, and `--uninstall` uses no directory that was missing when it
  checked. What is missing is made with `mkdir -m 0755` (no write for group
  or others, whatever the umask or a default ACL), and checked before
  anything is made in it. The script works in `.install.<pid>`, made 0700
  by `mkdir` without `-p` in `~/.local/lib/x0ne`, under umask 077, that
  directory and each file it writes there (0600) checked to be the user's
  alone as `ls` shows them (a mount that keeps no mode is refused); its
  clean-up knows that directory only once it is seen private, removes from
  it what the run made, each file by its name, and moves nothing: what
  another account put in a work directory that is not private is never
  installed. No directory is removed with what it holds: there is no
  `rm -r`, in the install or in `--uninstall`. It runs no `mktemp`. Line 2
  sets `PATH` to `/usr/sbin:/usr/bin:/sbin:/bin`, and
  the `PATH` given is never read; line 4 unsets `TMPDIR`, `CDPATH`, and
  `TAR_OPTIONS`, `GZIP` and `POSIXLY_CORRECT`, which would change what tar,
  gzip and the GNU tools do with what it checks; every program whose output
  decides a check has its exit status checked, none in a pipeline that
  would lose it; curl runs with `-q` (no configuration file), every option
  given, `--globoff` and `--retry 0`. `ci/tests/installer.sh` holds the structure
  (no variable read but `HOME`, `X0NE_ENGINE_VERSION` and
  `X0NE_ENGINE_RELEASES_URL`; the work directory set only once made and
  seen private; no `rm -r`, no `getent`, no `getfacl`), and
  runs the script with those variables set to a directory it must not
  touch, a `PATH` whose every program is a fake that leaves a trace, a
  `.curlrc` that would write one, and each kind of directory.
- **install.sh takes from the archive its regular files alone** (2026-12-13).
  The install.sh of 0.2.0-beta.8 extracted the verified archive and copied
  each binary by name with `cp`, which follows a link: a signed archive that
  held by mistake a link, a hard link, a device or a pipe under a binary's
  name would have installed whatever that led to. Now the script lists the
  archive (`tar -t`, `tar -tv`, each listing's status checked) before it
  extracts anything, and refuses it unless its entries are
  `x0ne-engine-x86_64-unknown-linux-gnu/`, a directory, and, in it, the
  eight regular files the release workflow packs, each once, none missing
  (a directory entry under the name of a program is refused as a link
  is); the files it extracts are the user's (`--no-same-owner`), their
  modes set by the script, 0755 for the four binaries, 0644 for the
  license files (no setuid bit, no write but the owner's, no binary without
  `x`); `TAR_OPTIONS` is not passed on; the new `x0ne --version` runs
  before anything is replaced; then each file is renamed onto its name in
  the release's directory, and one rename each puts a command's link onto
  its name. `ci/tests/installer.sh` signs archives that hold each of these
  entries, one that lacks license files or holds a name twice, and one
  with a setuid, a group-writable, a foreign owner's and a non-executable
  binary.
- **install.sh: a download cannot last for ever** (2026-12-12). No download
  had a time limit: a mirror or a release host that answers, then sends
  nothing more, held the install for as long as it kept the connection
  open, past the cap too, where the pipe is closed and curl, with nothing
  to write, never learns it. curl now gives up on a connection not made
  within 60 seconds, on a transfer under 1000 bytes a second for 60
  seconds, and after 120 seconds for `SHA256SUMS` or `SHA256SUMS.sig`, 3600
  for the archive (said in one sentence): the 9,606,440 bytes of
  0.2.0-beta.8's archive take 23 minutes at 7000 bytes a second, a 56
  kbit/s line; `timeout` stops curl 10 seconds later if it has not stopped
  by itself, and kills it 10 seconds after that. `ci/tests/installer.sh`
  plays a server that goes silent before any answer, in the middle of the
  archive and past the cap, one that keeps sending slowly, a curl that
  keeps no limit, and one that ignores SIGTERM.
- **x0ne-sdk: a policy kept past its reference's log proof** (2026-12-11).
  `AdmittedReference` kept the transparency proof it admitted, with the
  last second its quorum of cosignatures counts (`expires_at`), but
  `verify_key` and `verify_quote` never compared it with the caller's
  clock: a `Policy` kept beyond that second (604800 s after the quorum's
  cosignature for x0ne's log) still accepted new VMs, where a new
  admission of the same proof is refused as stale. It needed an
  application that keeps its `Policy` between verifications; it lets a
  quorum no longer fresh stand, it forges no quote. Both functions now
  refuse first, at the step `log-expired` (100), saying the proof expired
  and the reference must be admitted again on a fresh checkpoint;
  `AdmittedReference::log_proof_expires_at` tells when. The C ABI and
  `js/x0ne-sdk.mjs` admit the reference at each call and are unchanged. The
  relay had the same gap, between its start and its TD's document: that
  document, come after the date, is refused with 100
  (`remote_verify::verify_document`, `verify_snp_document`). One function
  for both, `transparency::Logged::fresh_at`.
- **install.sh caps its downloads** (2026-12-11). It downloaded
  `SHA256SUMS`, its signature and the archive whatever their size: a
  mirror (`X0NE_ENGINE_RELEASES_URL`) or whoever controls the release
  hosting could fill the disk before the signature refused a list of
  256 MiB, or the checksum an archive, whose size the signed list does not
  pin. Nothing was read or run before verification. Now 64 KiB for the
  list and for its signature, 128 MiB for the archive (14 times the
  9,606,440 bytes of 0.2.0-beta.8's), refused past the cap before anything
  reads the file. curl's `--max-filesize` refuses a larger size announced,
  and from curl 8.4.0 stops a transfer of no announced size at the cap;
  before 8.4.0 it does not (measured with curl 7.88.1: 64 MiB written
  under a cap of 64 KiB). So whatever its version curl writes to no file:
  what it receives passes through `head -c`, which writes one byte past
  the cap at most, then closes, and that byte refuses the download.
- **The README installs from the release** (2026-12-11). Its one-liner
  piped the `install.sh` of the `main` branch into `sh`: what `main` served
  ran, outside the release key, and the pipe exited 0 when curl was missing
  or the download failed. It now downloads the `install.sh` of the
  documented tag, the asset the signed `SHA256SUMS` lists and the release
  workflow attests, to a new file of its own that `mktemp` makes from a
  name under `/tmp` (0600, never in the current directory, which may be
  shared), with a curl that reads no configuration file (`-q`: a `.curlrc`
  could turn the certificate check off), and runs it by that name only
  when the download succeeded. The
  manual blocks of docs/install.md make their directory the same way, and
  the Debian package is installed by its name in that directory. That
  command still ran the script before anything had verified it: the README
  and docs/install.md now lead with the block that verifies it first
  (2026-12-13). It downloads the signed list and its signature, verifies
  them against the release key, checks the script's SHA-256 against the
  list, and only then runs the script; each download is held to https, a
  size and a time (`--max-filesize`, `--max-time`, and `head -c`, which
  holds the size with any curl), and one whose curl or `head` ends in
  error stops the block, with a status that is not 0, whatever bytes had
  come: curl's exit status is read on a descriptor of its own, since a
  signature and a checksum that verify say what the bytes are, not that
  curl ended well. The one-line command comes after it and
  says what it trusts, GitHub's HTTPS and not the release key; it now
  stops on a script that comes empty too, where `sh` exited 0 with nothing
  installed, and its size is held as the block's is: what curl receives
  goes through `head -c`, and curl's exit status reaches the command on a
  descriptor of its own, apart from the bytes downloaded, so that nothing
  a server sends can pass for it: the script runs only when curl and
  `head` ended well and the file is smaller than the size; otherwise the
  command ends with a status that is not 0, and nothing has run.
  `ci/tests/installer.sh` replays both. Who can
  push to `main` no longer changes what either runs; the release key
  decides for the block, the account that publishes releases for the
  one-line command.
- **docs/install.md: its two other blocks stop on a download that failed**
  (2026-12-18). The block that installs the Debian package and the one that
  verifies a release by hand send what curl receives through `head -c`
  since 2026-12-13, and a pipe keeps the status of `head` alone: a download
  whose curl ended in error once every byte had come (a larger size
  announced, the connection closed, curl exit 18) went on, the signature
  and the SHA-256 verifying, where the page says the block stops at the
  first command that fails. No byte was used unverified, and no release
  carried the blocks in that form. Each of their downloads now reads
  curl's exit status apart from the bytes (`rc`), as the block at the top
  of the page does, and stops the block unless it is 0;
  `ci/tests/installer.sh` replays the case at each download of both.
- **The documented blocks refuse a file that reaches its size**
  (2026-12-18). The block that verifies `install.sh` (README.md,
  docs/install.md), the one that installs the Debian package and the one
  that verifies a release by hand keep of each download no more than its
  size (`head -c`), and docs/install.md said that a download cut at the
  size leaves a file that the signature or the checksum refuses. That holds
  for the list and for the script, not for `SHA256SUMS.sig`: `ssh-keygen -Y
  verify` reads the signature and not what follows it, so a signature file
  of 65,536 bytes, a valid signature then other bytes, verified, and the
  block went on (measured with OpenSSH 10.0 on 2026-12-18; the list it
  then verified was the authentic one). Each block now stops, after the
  line that reads curl's status, unless the file is smaller than its size
  (`wc -c`), as the one-line command already did for the script;
  `ci/tests/installer.sh` serves such a signature to the three blocks.
- **The one-line command reads the status of its last `head`**
  (2026-12-18). `[ "$(head -n 1 "$f")" = '#!/bin/sh' ]` compared what the
  `head` that reads the script's first line printed, and lost its status:
  a `head` that printed the line and then failed let the script run, where
  the README says the file is run only when curl and `head` ended well.
  The line is now read by an assignment, whose status stops the command,
  as curl's status and that of the download's `head -c` already did;
  `ci/tests/installer.sh` runs the command with such a `head`.
- **SECURITY.md records CVE-2026-85670 in `tokenizers` 0.23.2**
  (2026-12-18): a crafted `tokenizer.json` makes the crate panic while the
  file loads, which stops the process. The lock holds the affected
  version, no 0.23 release fixed it on that day, and the RustSec database
  had no entry for it, so `cargo audit` and `cargo deny` report nothing.
  No client request supplies that file: it is read where a model loads,
  and SECURITY.md, "Known advisories", says for each way a model is
  loaded which pin its bytes meet before they are parsed, and the two
  reads that meet none (the second read of a sealed model's store, Ministral
  3's tokenizer aside, and `--model-dir` without a digest).
- **The relay's local endpoint refuses web pages** (2026-12-11). It pinned
  `Host` to the loopback and compared the bearer in constant time, but read
  no `Origin`. A browser sends `Origin` on every cross-origin request and
  on a POST; the CLI, x0ne-sdk run in Node, curl and server-side clients
  send none. Every request that carries one is now refused with 403 before
  the bearer is read, whatever the origin (`null` and the endpoint's own
  included), a CORS preflight too: a page the user opens cannot drive the
  session with a bearer it was given, nor probe one. No origin is allowed
  for now (`local_api::guard`;
  `cloud_e2e_tests::a_request_that_carries_an_origin_is_refused_before_its_bearer`).
- The SDK seals nothing past the evidence its key was verified on
  (2026-12-13). A verified key carries `evidence_until_unix`, the first
  second at which one of the SDK's own checks would refuse the same bytes:
  the session's end less a minute, a certificate past its notAfter, Intel's
  TCB info, QE identity or CRLs past their nextUpdate or age limit, an NRAS
  token at its `exp`, a GPU certificate chain past the date NRAS signed for
  it (a chain without a date, or with one the calendar does not have,
  refuses the GPU), a stapled OCSP `good` under `required` (its nextUpdate, its age, its
  responder's and its issuer's certificates), the reference's log admission
  (`log.admitted_until_unix` in its provenance) and its signature (every
  OpenPGP expiration time read, the archive key's self-signature's and the
  subkey's back-signature's among them). No clock skew extends an end:
  until now an NRAS token was taken at its `exp` and an OCSP response 300 s
  past its nextUpdate, by the relay and the TD as by the SDK.
  `seal_chat` and `seal_chat_stream` refuse from that
  second (`E2eError::KeyExpired`); before, they refused only at the
  session's end. The C ABI's summary carries the field, and its seal ops
  refuse with code 110, step `key-expired`, which a page matches instead
  of the text. `model_key::release` refuses from the same second. In Rust
  the deadline is `VerifiedKey::evidence_until_unix()`, a method over a
  private field, so no caller moves it;
  `VerifiedKey::evidence_deadline` reads one deadline by its name
  (`attest::deadline`). The JS loader refuses a module whose verified key
  carries no `evidence_until_unix`.
- The SDK holds Intel's documents to the caller's memory of the newest it
  saw (`collateral_memory`, `verify_key_remembered`; in the C ABI,
  `collateral_memory` in and out): a TCB info or QE identity of a lower
  evaluation or an older issueDate, a CRL of a lower number or an older
  thisUpdate, is refused under `strict` and named under `transparent`
  (`collateral_rollback`); a CRL without a number is not taken where one
  is known. A fresh memory starts at a floor compiled from
  Intel's documents in the repository. A memory that cannot be read, an
  entry that is not its document's and an explicit `null` included, or too
  full (256 documents)
  to keep the documents of a key, refuses the key with code 76 at
  `collateral-memory`: nothing is accepted and then forgotten. The JS
  loader keeps the memory in `localStorage` and, between `connect()` calls,
  in the page, where it never goes back: a call reads it after its last
  network wait and stores at once, so two calls made together cannot undo
  each other; it goes on when `localStorage` refuses access, a read or
  a write, naming which memory was refused (`persistence`), refuses a
  stored memory it cannot parse, or the JSON `null` (76), without clearing
  it, and closes the key before any error after its verification leaves.
  Dates written `YYYY-MM-DDThh:mm:ssZ` (Intel's documents, the GPU chains')
  are read only when the calendar has them: 31 February was carried over
  to March, by the relay and the TD as by the SDK.
- Under `strict`, a receipt whose view of Intel's latest collateral is dated
  more than 300 s after the checking clock is refused, by the SDK and the
  relay (`tcb_disclosure::strict_receipt_check`); before, its age read 0.
  The crate's skews are one constant, `nras::CLOCK_SKEW_SECS`.

- Hybrid post-quantum key exchange (X25519MLKEM768, RFC 10024) on the attested
  TLS channel, between a relay and a TD of this version (2026-12-11). The
  host and the network can keep the bytes of that channel today and read
  them once X25519 can be broken; with the hybrid group a session's keys
  come from two secrets, X25519's and the group's other one. `tls::provider`
  moves from rustls' ring provider, which has no such group, to its
  aws-lc-rs provider, with the two AES-GCM suites and the nine signature
  schemes of before, and two groups where there were three: the hybrid
  group, then X25519 (`tls::KeyExchange`). P-256 and P-384 get no session
  any more, at either end.
- The two versions meet. The relay sends a key share for each of its two
  groups in its first ClientHello, so a TD built before still serves it,
  with X25519 and no second round trip; and the TD still serves a relay
  built before, which lists X25519 first, with X25519. rustls' server takes
  the first group of its client's list that it has: only
  `x0ne-infer --tls-key-exchange hybrid-only`, off by default, makes the TD
  refuse at the handshake a relay that does not offer the hybrid group
  (`handshake_failure`, no ServerHello). A machine on the path that takes
  the hybrid group out of the relay's ClientHello gets no session either.
- Each end says which group it computed a connection's keys with: the
  relay in its `verifying` line, the TD at start-up for the groups its
  listener takes, then in its journal for a connection made without the
  hybrid group (the 1st, the 2nd, the 4th, the 8th...) and in two counters
  (`Stats::hybrid_handshakes`, `classical_handshakes`).
- What it does not cover (`x0ne-infer/THREAT_MODEL.md`): authentication is
  unchanged and classical, the two P-256 certificates and the ECDSA
  signatures of the handshake, Intel's quote, the Ed25519 receipts; the
  model key's HPKE and the SDK's caller-sealed path wrap to X25519 alone;
  no run on real hardware has used this channel yet.
- The build gains C. rustls' aws-lc-rs provider links AWS-LC, which
  aws-lc-sys 0.47.0 (under aws-lc-rs 1.19.0) compiles from the source the
  crate carries, with the C compiler the CI image already had: no CMake, no
  bindgen, no Go. `.cargo/config.toml` sets `AWS_LC_SYS_USE_SYSTEM` to 0
  for every build of this tree: left unset, that build script links an
  AWS-LC installed on the build machine when it finds one. ring stays in
  the build, for reqwest's own HTTPS and for rcgen; no code of
  `x0ne-infer` names it but tests, which build the relay and the TD of
  before on it. `THIRD_PARTY_LICENSES.html` carries AWS-LC's own license
  file (`about.toml`).
- The claim guard holds 170 phrases, 5 more: the names of the hybrid groups
  in their other spellings (`x0ne-infer/tests/public_claims/rules.tsv`). The
  wording of the first entry above passes in three files, this one,
  `docs/attested-channel.md` and `x0ne-infer/THREAT_MODEL.md`
  (`allowed.tsv`); any other phrasing of it, and those names anywhere else,
  fail `tests/public_claims.rs`. Since this section is released
  (2026-12-18) the guard, which reads this file down to its first released
  section, reads the entry no more, and `allowed.tsv` lists the two other
  files.
- The session's stop holds for every request,
  whatever stopped it: the check of a connection's session quote, a receipt
  or a stream the relay refuses, the relay's own stop, and the loss of the
  TD for what has not been sent. One value says whether the session may
  still send (`remote_verify::Halt`); the one call that hands a request to
  a connection, and every hand-out of a connection to a request, read it
  and hand out under that read, and every wait of a request ends when it
  changes, the wait for its body included, but for one: a connection that
  a request is opening when the TD is lost is left to its own outcome,
  80 s at most. At a stop every connection is
  closed, those in use too: a request handed over just before it is cut
  with its connection, and a write already in that connection's hands may
  still complete; no request is handed to a connection once the stop is
  recorded. Until 2026-12-12 the stop was looked at once, when a request
  asked for a connection; until 2026-12-13 only a refused session quote
  was looked at where a request is handed over: a request that waited
  went out after a receipt failed (2026-12-13).

### Fixed

- The relay's lanes and its line:
  defects of availability, older than the batch of one client and made
  wider by its lanes. A caller that stops reading its answer no longer
  keeps its lane: its connection is closed once it has taken no byte of
  the answer for 30 s (`server::StalledWrites`; hyper times no write).
  A chat request takes a place at its head, before its body is read, four
  places a lane and 64 at least beside the lanes, and holds it to the end
  of its answer; one more is told busy at once
  (`local_api::waiters_at_most`); until then each waited with its body for
  up to 120 s, however many came, and from 2026-12-11 to 2026-12-13 a body
  waited for its check outside the line. Every wait of a request ends at
  its own deadline, the instant its caller hangs up, or the instant the
  session stops (`remote_verify::TdClient::awaits`). The relay opens its
  connections to the TD one at a time and waits out a session quote the
  TD's limits turn away, whenever it comes and within the request's own
  wait: of the first 16 requests of a TD of 16 lanes, sent at once, six met
  those limits and got a 503 (lab). The requests that wait for a
  connection get one in the order they came, and a new connection that
  fails fails the requests then waiting, in the same step
  (`remote_verify::Pool`). A body not whole 30 s after its head is cut,
  408 (`local_api::BODY_WITHIN`). The relay gives a TD 32 lanes at most,
  whatever its `/v2/ready` names, and says so once
  (`local_api::MAX_TD_LANES`): its places, and what they hold, stay those
  of 32 lanes. A chat body is decoded once, one at a
  time, what its decoded form takes counted before it is built and 64 MiB
  at most (`local_api::ChatBody`, `local_api::DECODED_AT_MOST`); until
  2026-12-13 it was decoded whole before it was judged, and again in its
  turn. docs/api.md says these, docs/limitations.md what a local caller
  can still hold (2026-12-13).
- Three defects that an audit found on 2026-12-13 in the relay's line as
  it was rebuilt that day. A body is read part by part into
  one buffer that never takes more than its route's largest
  (`local_api::whole`): until then each part was kept until the body
  ended, so that 1 MiB in HTTP chunks of one byte held
  38.5 MiB of a place stated to hold its body; it now holds
  1.5 MiB, its connection's buffers counted
  (`x0ne-infer/tests/relay_body_intake.rs`); the post of a model owner's
  wrapped key is read the same way. A request whose new
  connection the TD's quote limits turn away is back in the line, at its
  place, in the step that records it: a connection given back at that
  instant no longer goes past it to a later request
  (`remote_verify::Opening`). A request that has its connection, not yet
  ready, ends at the loss of the TD as at a stop, where it held its lane
  and its place until its own wait ran out and was then told busy
  (`remote_verify::TdClient`) (2026-12-13).
- What a second audit of that line found the same day. When
  the wait that the TD's quote limits impose ends, the relay wakes the line
  itself: a request that had waited from before it no longer sleeps until
  its own deadline once the one that met it has gone on another connection
  (`remote_verify::Pool`). A body still coming ends when the session stops
  or loses its TD, with the session's answer, where it kept its buffer and
  its place for up to 30 s (`local_api::Received`). The post of a model
  owner's key is received in a place of the relay and within 30 s, and a
  session that takes no such key answers it 404 with its body unread. A
  request whose wait runs out on a session that lost its TD is told of the
  loss, not busy. What the relay writes for the TD from a body is held to
  the body's bytes and 16 448 more before the rules judge it
  (`local_api::FOR_TD_BEYOND`). A body cut at its 30 s keeps its place
  until its 408 is out (2026-12-13).
- The line for a connection to the TD follows one rule:
  every usable connection, and the turn to open one, is at the request
  that waited longest, by one function under the line's lock
  (`remote_verify::Pool::hand_out`). A connection that an opening yields
  goes to that request, not to its opener when that is another; a
  connection the TD closed is dropped before any is assigned; what was
  handed and not taken yet is handed again from the oldest request on.
  Until then a request whose connection the TD closed in its hands could
  lose its rank to a later one and wait to its deadline behind it. The
  TD's lanes are the relay's from the instant the TD is ready, for the
  requests that already wait too. A stream's 15 minutes count from the
  instant its request has its connection, not from its wait for one: the
  relay no longer cuts, and loses the session on, a stream that the TD
  sends in its time. The model owner's routes wait for their connection
  as a chat request does, in a place, within 120 s, a stop or their
  caller's leaving ending the wait, a lost session never telling them to
  come back. A body at the route's largest that the relay's stream fields
  would take past what the TD takes is answered 413 by the relay, and a
  whole sealed request past the largest of its kind at the part that
  passes it (2026-12-13). A request that waits for one of the TD's lanes
  is told that the session expires the instant it comes within 60 s of
  its expiry, as before 2026-12-13, and no longer waits on to be told
  busy; a session that stopped, lost its TD or comes near its expiry
  never answers busy. The SDK's requests for the TD's key document and
  for the session's collateral (`/v2/e2e/key`, `/v2/e2e/collateral`) end
  what they wait for at the session's stop or loss, when their caller
  hangs up, and 120 s after they came (2026-12-14). The wait for a lane
  follows the session's clock: it reads that clock again twice a second,
  so one set forward or back meanwhile is followed within the second,
  where the instant of the expiry's 60 s had been read once as the wait
  began (after a clock set back, the wait ended early, on the busy 503 of
  a session that still served); the request keeps its rank for a lane,
  and its own 120 s do not move. Collateral the relay kept, less than ten
  minutes old, is answered at once whatever the session's state and
  whatever another request is doing: it had been read under the lock that
  puts the fetches one after the other, so that while a request held that
  lock a session that had stopped or lost its TD answered for itself with
  a collateral in hand, and one that served made the request wait behind
  the fetch (2026-12-15).

### Added

- Qwen3's thinking mode, per request (2026-12-18):
  `chat_template_kwargs: {"enable_thinking": true}` turns it on for one
  request; absent, `false` or `null`, it is off, as before. On, the block
  that opens the text leaves apart from the answer: `reasoning_content` on
  a whole answer's message and on a stream's deltas, with `reasoning`
  beside it, the same text. `max_completion_tokens` bounds reasoning and
  answer together. The receipt commits to each apart
  (`reasoning_commitment_hex`, absent when thinking was not asked: such a
  receipt's signed bytes are unchanged), and x0ne-sdk refuses a reasoning
  text that opens no commitment, a commitment whose text is not shown, and
  the two fields shown as different texts. Refused with a 400 that names
  the field: on a model without the switch (any family but Qwen3), with a
  `response_format` schema, on the relay's `/v1` route, on the
  caller-sealed stream and on the blind batch. Tested on simulated TDs,
  not run on a GPU nor in a TD (docs/api.md, "Qwen3's thinking mode").
- gpt-oss's prompt format, not served (2026-12-18):
  `x0ne-infer/src/harmony.rs` writes gpt-oss's prompt as its template does
  and splits an answer by channel (`analysis` the reasoning, `final` the
  answer), held to five prompts of `openai/gpt-oss-20b`
  (`x0ne-infer/tests/arch/gpt_oss/harmony_golden.json`). No engine of this
  tree runs gpt-oss and the catalog has no entry for it. For that model a
  receipt would sign the effort applied, `reasoning_effort` (`low`,
  `medium` or `high`), only beside a reasoning commitment; the field is
  absent on every other model, whose signed bytes are unchanged
  (docs/api.md, "gpt-oss's reasoning effort").
- A batch of one client: a session config's `batch` names
  `scope: "client"` (the one value before `"sealed_caller"`, below), and the TD serves the
  requests of its one pinned client in steps together, one batch key per
  step (a caller-sealed request is a key of its own), the batch drained
  before another key's request takes a slot. Receipts sign
  `isolation.requests_batched_within_client: true` there and leave it out
  elsewhere, keeping their bytes; the relay and x0ne-sdk refuse a receipt
  that signs `requests_batched_across_clients: true`. The TD's `/v2/ready`
  names its `lanes`, the relay sends that many requests at once (32 at
  most; one to a TD that names none). The engine stepped is x0ne Core's
  blind batch;
  docs/limitations.md says what the host can learn of the batch
  (2026-12-11).
- The session batch behind a flag of the relay, off on every node this
  version serves (2026-12-18): `x0ne-engine-proxy --session-batch
  LANES,MAX_CTX,CHUNK[,PAGES]` writes the scope `"sealed_caller"` and that
  shape into the session config, for a Qwen3 dense model only (any other
  stops with 96 before the config). No caller of this version passes the
  flag: `x0ne-engine cloud` starts its relay without it, so no session
  config it writes names a batch. A cloud TD whose config does name the
  session batch serves it on TLS connections whose write delay is the
  batch's reader bound (30 s), where it stopped at the load (72) before;
  tested on simulated TDs, never run on hardware. A step that fails costs
  the requests it held an error and
  every other request a 503 with the code `out_of_service` (in clear with
  `Retry-After`, or sealed for a sealed request that waited in the batch's
  line); the TD's `/v2/ready` says `out_of_service`, and the relay holds
  its TD lost and gives the same 503 to every request it has not handed
  over.
- The scope `"sealed_caller"` of a session config's `batch`,
  not served in this version: x0ne Core's session batch and its
  shape (`lanes`, `max_ctx`, `chunk`, `pages`), whose steps would hold the
  caller-sealed requests of one batch secret, `/v1` a key per request.
  x0ne-sdk takes it and no other batch, and seals a client session's secret
  in its requests to such a TD alone (`Client::with_batch_secret`; the C
  ABI's `batch_secret_hex`, drawn once per key by `js/x0ne-sdk.mjs`). On
  2026-12-17 no relay wrote the scope, and the cloud TD stopped at the load
  of the session batch (72); the entry above says what changed the day
  after.

### Changed

- `cargo audit` and `cargo deny` were run again on 2026-12-18, against the
  RustSec database at its commit f609dda of that day (`SECURITY.md`, Known
  advisories). `cargo audit` (0.22.2, 1659 advisories, no network during
  the run) finds no vulnerability in the root's lock (388 crates), x0ne
  Core's (46) or the fuzz targets' (336), and one warning, `paste`,
  unmaintained, in the root's and the fuzz targets'. `cargo deny check`
  (0.20.2), online, passes on the root's workspace: advisories, bans,
  licenses and sources ok, no yanked crate. No dependency of the locks
  changes for it.
- The copy of x0ne Core changes by its comments alone (2026-12-18,
  fingerprint e35ef86e581f, `x0ne-core/PROVENANCE.md`): six files reworded,
  no code. `x0ne-infer` prints the new fingerprint when it loads a model.
- install.sh says how a download failed: the HTTP status, the cap, the
  connection broken during the transfer (curl 56), the transfer ended
  before the size announced (curl 18), or a URL or redirect that is not
  https (curl 1). A download cut short was reported as "HTTP status 200"
  (2026-12-11).
- docs/install.md: Debian and Ubuntu run `apt-get update` before
  `apt-get install curl openssh-client` (a fresh slim image knows no
  package before it); already root, as in a container, which often has no
  `sudo`, drop `sudo` from the .deb block's last line; `--version` and
  `--uninstall` run the saved installer, `sh "$f" --uninstall` (2026-12-11).
- docs/verification.md said the measurements published for a release were
  built into server and clients and that a client takes
  `--expect-measurement`. No binary of the release archive does: the relay,
  `x0ne-engine-proxy`, pins the image through the signed reference;
  `measurements/<version>.json` is `x0ne-infer`'s, in the VM image.
  `tests/doc_claims_follow_code.rs` holds the text to the code (2026-12-11).
- The .deb no longer suggests `x0ne-gcloud-repo`, a package that exists on
  x0ne OS alone; the package made for x0ne OS by `make deb`, from the same
  control file, loses the field too (2026-12-11).
- `THIRD_PARTY_LICENSES.html` carries Oniguruma's BSD-2-Clause notice
  (compiled by `onig_sys`) and the MIT notices of esaxx and sais-lite
  (compiled by `esaxx-rs`), which the crates' own license files did not
  hold (`about.toml`, 2026-12-11).
- SECURITY.md, "What the SBOMs list": the CycloneDX files and the lists
  `cargo auditable` embeds come from `cargo metadata`, which counts the
  features dev-dependencies turn on; from the crates of the release
  binaries they name 49 crates no binary is built with (candle, gemm,
  quinn, zip among them), which a scanner will report against those
  binaries, and the command that lists what they are built from
  (2026-12-11).
- install.sh is minimal (2026-12-13), and installs to `~/.local` only: the
  binaries in `~/.local/lib/x0ne/v<version>/` (with the four license files of
  the archive), the commands in `~/.local/bin`, links to them. Each install
  puts its version in a directory of its own, each file by a hard link
  and one rename there, never by a copy, then switches each command's
  link to it by one rename; a version
  installed before stays until `--uninstall`. Removed, and why:
  `X0NE_ENGINE_INSTALL_DIR` and `X0NE_ENGINE_BINARIES_DIR`, and with them
  the following of system links (`/bin -> usr/bin`) on their way: four
  audits in a row found holes in that code, and the default layout needs
  none of it (the system resolves `HOME`); elsewhere, install the Debian
  package as root (docs/install.md gives no steps to copy the programs by
  hand: two audits found holes in those too). The count of a group's
  members (`getent`) and the reading of ACLs (`getfacl`), by which a
  directory its group can write passed: one of the four directories of the
  install is given `chmod go-w` instead, which the script says, and `HOME`
  or a directory above it is refused, the `chmod` named. Every `rm -r`: an
  install renames each file onto its name (the same version again is never
  away, and a file of the user's in its directory stays), and
  `--uninstall` goes by the receipt each install leaves in its release's
  directory (`.x0ne-receipt`: the SHA-256 and the name of each of the
  eight files, the text of the three links). It removes a file only when
  its name and its SHA-256 are a line of the receipt, a command only when
  it is a link whose text is one and its program is not kept, then the
  receipt and the directory if
  it holds nothing else, and nothing else; what no receipt lists is kept
  and named: a file changed since, a release's directory without a
  receipt (or with one that is not a regular file of the user's that no
  other account can write) and the commands that lead into it. Each
  release's directory is held as the four directories are before
  anything in it is removed, and everything is examined before anything
  is removed. An install made by 0.2.0-beta.8 (`~/.local/lib/x0ne/bin` and
  the commands that are links into it) left no receipt, and is removed by
  what stands for one in the script: the SHA-256 of that release's four
  binaries, from its signed archive, and the text of its three links; what
  does not match is kept and named (docs/install.md gives the `rm` lines).
  Every command `--uninstall` keeps is named, with the reason. The record `.x0ne-installed`, one file in the
  binaries' directory for the whole install: the receipt of each release's
  directory, above, replaces it. A version that is
  not the name of a release is refused: `<number>.<number>.<number>`, each
  of digits alone, then nothing, or `-` or `+` and what follows (`latest`
  and `1.2-rc.3` are refused); so is an empty one (`--version=`,
  `X0NE_ENGINE_VERSION` set to nothing), which no longer installs the
  default release. The `gh attestation verify` the script ran when gh 2.102.0 or later
  was installed and logged in: a check on top of the signature, which most
  machines skipped; docs/install.md gives the command to run by hand.
  Releases without `x0ne` (0.2.0-beta.7 and before), which the script now
  refuses, and the clean-up of their copies: `x0ne-engine-cloud`, which
  0.2.0-beta.7 copied into `~/.local/bin`, stays there, and the binaries of
  0.2.0-beta.8 in `~/.local/lib/x0ne/bin` stay too when a later version is
  installed (the script says so; `--uninstall` removes them). The checks of `head -c`, `/dev/fd`,
  `timeout --foreground` and `mv -T` before any request: without them a
  download, or the install, fails and nothing is installed. What the script
  refuses: a `~/.local`, `~/.local/lib/x0ne` or `~/.local/bin` that is a
  link (to a dotfiles directory, say) or not the user's, and `HOME`, or a
  directory above it, that its group or others can write. The line for a shell startup file is given
  only when no directory above `HOME` is root's, sticky and writable by
  others (as `/tmp`), and for a path a `PATH` entry reads as it is.
  One install or uninstall works at a time, under one lock: each makes
  the directory `~/.local/.x0ne-install.lock` once `HOME` and `~/.local`
  passed their checks, before it looks at `~/.local/lib/x0ne` and
  `~/.local/bin`, and removes it when it ends; a run that finds it stops
  (two installs at once could leave the three commands on two versions,
  and an uninstall could remove the commands of an install beside it); a
  run that was killed leaves it, and the message gives the `rmdir`; what
  the clean-up cannot remove, its lock or a file of its work directory,
  is named and makes the run fail, and no signal is taken while the
  lock, the work directory or a link is made and noted, nor during the
  clean-up. The script expands no file name pattern (`set -f`): what
  `~/.local/lib/x0ne` holds is listed by `ls`, and a listing that fails
  stops an install before any request, an uninstall before it removes
  anything (a directory the script made before, or its `chmod go-w`,
  stays). A name that `ls -ldn` cannot examine (a path too long, a read
  error) is never taken for one that is not there: it stops the run, an
  uninstall with nothing removed. `~/.local/bin` is compared with each
  directory of `~/.local/lib/x0ne` by its own name, a line feed in it too
  (`find`, run from `/`). A release's directory
  that is a mount point is refused, whatever is mounted there, and so is
  a filesystem without hard links (`ln`: a hard link crosses no mount
  point, where `mv` would copy, not rename), and the `x0ne` renamed into
  the release's directory is run from there before any command's link
  moves: one that does not run there stops the install, and the commands
  stay on the version they led to. A command's link must lead to that
  program before it takes the command's name: under a mount that follows
  no link (`nosymfollow`) the install stops at the first command. A link or a rename that fails says
  which file it stopped at, that those before it are renamed, and that
  no link was changed, with `ln`'s or `mv`'s own error to resolve; the
  `chmod` a refusal gives has its path quoted for a shell. `--uninstall` takes no version (with `--version`
  it stops before it removes anything; `X0NE_ENGINE_VERSION` is not read
  for it, as in 0.2.0-beta.8), and
  exits 1, and names them, when a file of a release, a release's
  directory that is empty, a command or its lock could not be removed; it
  exited 0 before, whatever `rm` had left. It removes a command only after
  the program it leads to: a program that `rm` leaves keeps its command,
  which is named, and the receipt stays for the next run, so that no
  program is left without its command.
### Models

- `ministral3:14b` is in the catalog again, served by x0ne Core
  (2026-12-12): Mistral AI's Ministral 3 14B Instruct 2512, Apache-2.0, its
  text model, in BF16. The entry pins
  `mistralai/Ministral-3-14B-Instruct-2512-BF16` at its commit of 2026-11-24
  (`e4cc0348`): nine files, 27,907,278,830 bytes, which are byte for byte
  those of the entry that left the catalog on 2026-11-04, so its served
  digest is the same, `ba565c1c…`. The repository without `-BF16` holds FP8
  weights, a format x0ne Core does not load. `registry::catalog::ARCHITECTURES`
  takes `ministral3` beside `qwen3`.
- x0ne Core runs the family on the GPU (`x0ne-core/PROVENANCE.md`, a new
  copy): no q/k norm, YaRN frequencies, Llama 4's scale on q past 16,384
  positions; the checkpoint's vision tower is named and never read.
  `core_backend::core_config` hands Core a Ministral 3 `config.json` as
  written, after this engine's own parser read it; the backend asks the
  tokenizer for the family's markers and ends an answer on `</s>`, where it
  asked every tokenizer for ChatML's. The blind batch does not take the
  family: a session config that names a batch for it is refused.
- The context served is 16,384 tokens of the model's 262,144
  (`core_backend::core_context`): the positions before the scale on q
  changes. x0ne Core's reference of the whole model reaches 17,408
  positions since 2026-12-13 and its gate covers the 1,024 past 16,384; the
  context served has not changed with it. A prompt of 16,384 tokens or more
  gets the 413 of any prompt past its model's context.
- A chat is prompted with the release's template and the messages it holds
  (`core_backend::core_chat_prompt`): no default system message is added.
  The release's template opens a chat that has none with its own, which
  states the day's date; the engine before x0ne Core added it with the date
  left as a placeholder. A caller's `system` message is written as the
  template writes one; a `developer` message is a user's turn, as every
  role the API does not define (the release's template reads it as
  `system`); no tool. Held to transformers 5.27.0 on the release's files,
  text and ids, on 16 conversations (`tests/arch/ministral3_core_template.json`);
  one rendering changed for it, in every build: an empty message among
  several of one role in a row adds nothing, where it added a blank line.
- Measured on an RTX 5090 on 2026-12-12 and 2026-12-13, not on an H100 and in
  no TD (`docs/models.md`, Ministral 3 14B): x0ne Core's quality gate compares
  each route of its engine with the same model in F32 (transformers 5.27.0 on
  a CPU) over a corpus of 24,735 positions, below 16,384 positions and past
  them, by the KL mean, median and 99th percentile, the share of the same top
  token and the perplexity, with a ceiling on any position; each gate is what
  transformers in BF16 shows against F32 on the same positions, at the upper
  edge of its sampling uncertainty (written before the engine ran against
  them). Every route passes every gate (below 16,384: KL median 1.2e-5 on the
  prefill and 1.3e-5 on the decode and the session, against 1.7e-4; the same
  top token at 99.7% and 99.6%). Of seven defects made on purpose six are
  caught; q and k stored by truncation instead of rounding are not: F32 shows
  the defect (KL median 1.3e-5 to 1.8e-5 on the decode) but the gates, set at
  what transformers in BF16 costs, sit five to nine times above it. Two checks
  added to x0ne Core later that day catch it (measured 2026-12-14): a kernel
  test that holds every BF16 value that kernel stores to the nearest BF16,
  ties to even, with no tolerance, and a regression gate that holds each
  route's KL median to a recorded run of the engine within 7.8% (the
  truncation is at 1.40 to 1.80 times it); the second shows sameness with
  that run, not correctness. Until
  2026-12-13 the gate compared two sequences with x0ne Core's F32 reference by
  the largest KL of a position, which the prefill missed at one position where
  correct computations differ by more than the gate; then, for some hours,
  each route with transformers in BF16 at three times what it shows against
  F32, a reference as far from F32 as the defects to catch. Through this
  engine, the corpus fed as a server feeds it below the 16,384 positions
  served passes the gates of those positions (KL median 1.3e-5), and the
  reference's question is answered with x0ne Core's 32 tokens, their ids
  compared. The arena is 28.02 GiB at the 16,384 tokens served.
- What Ministral 3's own template refuses is refused (2026-12-13, after a
  review of the branch): `arch::ministral3_refusal` mirrors the checks of
  the release's `chat_template.jinja`, in its order and in its words, and
  `LoadedModel::try_chat_prompt`, which both servers now call, makes it a
  `backend::ChatRefused`, a 400 before the model runs. x0ne Core refuses
  for Ministral 3 an assistant turn with no text, a single message that is
  not a user's or a system's, a conversation that opens on a tool message or
  on a role the template does not know, and a role its predecessor does not
  allow. Held to transformers 5.27.0 on 1,965 conversations
  (`tests/arch/ministral3_template_table.json`, made by
  `x0ne-infer/scripts/make-ministral3-template-table.py`): 1,518 refused in
  the template's words, 447 written as it writes them (a developer or tool
  message as a user's). A conversation that opens on an assistant message
  followed by a user's is written: the template writes it.
- x0ne Core serves Ministral 3 with the release's tokenizer.json alone
  (2026-12-13): its SHA-256, the catalog's, is checked when the backend
  opens and when it loads, before the file is parsed
  (`core_backend::core_tokenizer_check`). That no message can type a marker
  was shown for that file; another tokenizer whose markers are declared
  special could read a typed `[/INST]` as the control token.
- With the new copy of x0ne Core comes what it merged since 2026-12-09, on
  the Qwen3 path too: the attention kernels outside the blind batch
  normalize by the fast path of the division alone, the tensor-core prefill
  kernels flush their exponentials to zero below 2^-126, and a Qwen3-MoE
  engine prefills through every expert (no entry of the catalog is one). The
  kernel set printed at load changes with them.
- `ministral3:14b` is `open-weights` in the openness table
  (`x0ne-infer/src/openness.rs`, 2026-12-15), found by its served digest
  `ba565c1c…`, which read `unknown` until now. Read that day at the
  catalog's commit: the model card states Apache-2.0 for the weights, in its
  metadata and its text, and the repository holds no licence file; the
  repository is public and not gated, and its six shards have the catalog's
  sha256; the card names no training set and no training code, so the level
  is not `fully-open`. A model in shards has no file key in the table:
  `openness::lookup` finds it by no shard and no index, and `lookup_served`
  answers without `weights_sha256` for it. The tests hold each served entry
  of the table to the catalog: its served digest, its repository, its
  licence and the commit its source names.

## 0.2.0-beta.8 — 2026-12-10

- docs/limitations.md names a known weakness, left open: the prompt's
  content changes the GPU's speed under its power limit (measured on an
  RTX 5090 on 2026-11-27, on a path this release does not serve; not
  measured on an H100 nor on the dense models served) (2026-12-10).
- The transparency log `x0ne.co/tlog/engine` is pinned since 2026-12-06
  (`scripts/pin-transparency-log.sh`): 2 witnesses, quorum 2, maximum age
  604800 s, tiles at `https://inference.x0ne.co/tlog/engine/`. A release relay of this tree that checks the
  reference's signature, built before that without debug assertions and
  without `test-archive-key`, pins no log and refuses every reference: with
  99 if it was built before the archive key was pinned, with 100 after.
- The x0ne archive key is pinned since 2026-12-02, primary
  `4ABAB3DA15976EB6054D030B2467A45BD3127429` (`scripts/pin-archive-key.sh`,
  keyring `x0ne-infer/archive-key/x0ne-archive-keyring.gpg`). A release
  relay of this tree that checks the reference's signature, built before
  that without debug assertions and without `test-archive-key`, pins none
  and refuses every reference with 99.
### Security

- `p521` 0.14.1 and `ecdsa` 0.17.1 in the root's and the fuzz targets'
  locks, `ecdsa` 0.17.1 in local mode's, for RUSTSEC-2026-0662
  (`SECURITY.md`, Known advisories): with `ecdsa` 0.17.0, two deterministic
  P-521 signatures over chosen long prehashes give the private key away. A
  build from these locks holds no P-521 ECDSA signer: `p521` comes in only
  through `hpke`, built for key agreement without its `ecdsa` feature.
  `THIRD_PARTY_LICENSES.html` names the new versions.
- `x0ne-engine-tlog cosign` keeps a witness's state as the relay keeps its
  own (2026-12-09). It checked the owner and the mode of neither the state
  nor the directories on the way to it, nor the mode of its lock: another
  user who could write in one of those directories could remove the state,
  and the witness, back at size 0, would cosign a checkpoint its log signed
  for another history. The state's directory is now reached and checked as
  the relay's state directory is: walked from `/` through no link but
  root's or the user's, every directory on the way root's or the user's and
  writable by no one else unless root's and sticky, the directory itself the
  user's alone. The state and its lock are the user's, the state writable
  and the lock open by no one else, both opened relative to the directory
  checked. A lock another request holds is waited for 30 s at most ("tlog
  state busy"), where it was waited for without end.
- `serde_json` 1.0.157 in the root's, x0ne Core's and the fuzz targets'
  locks, for RUSTSEC-2026-0650 and RUSTSEC-2026-0649 (`SECURITY.md`, Known
  advisories). With 1.0.151, which this tree had, a request body of 85,361
  bytes made as RUSTSEC-2026-0650 shows aborted a minimal axum server that
  takes `Json<serde_json::Value>` on tokio's default runtime, as
  `x0ne-infer` does (measured on 2026-12-08); with 1.0.157 it got a 422.
  `THIRD_PARTY_LICENSES.html` names the new version.
- `cargo audit` and `cargo deny` were run again on 2026-12-05, against the
  RustSec database at its commit 7720381 of that day (`SECURITY.md`, Known
  advisories). `cargo audit` (0.22.2, 1617 advisories, no network during
  the run) finds no vulnerability in the root's lock (382 crates), x0ne
  Core's (46) or the fuzz targets' (331), and one warning, `paste`,
  unmaintained, in the root's and the fuzz targets'. `cargo deny check`
  (0.20.2), online, passes on the root's workspace: advisories, bans,
  licenses and sources ok, no yanked crate. Nothing in the locks changes
  for it, and `THIRD_PARTY_LICENSES.html`, regenerated, is unchanged.
- A whole answer, and its error, leave when they are decided (2026-12-04).
  A whole answer of `/v1/chat/completions` and of the caller-sealed route
  no longer waits for a Padme number of 100 ms ticks after its turn began,
  one second at least: it leaves as soon as its body is built, and its
  turn, its lane and its queue place come back then. An error or a refusal
  of a whole answer leaves the same way, when it is decided: a body that
  is not JSON or is no chat request, a model's name not served, a prompt
  past the context, a failed generation, a panic, an answer that cannot be
  sealed, and on the sealed route a whole request that does not open. Held
  to the second while answers were not, an error would have been told from
  an answer by that wait alone. The bytes are unchanged: the body padded to
  a Padme size of 16 KiB at least, a head of one length. Streams are
  unchanged: their frames, their count, the turn's size of ticks, and the
  one-second floor of a refusal whose request says it is a stream
  (`"stream": true` in its JSON, or the chunked media type on the sealed
  route).

  What this gives up: the time of a whole answer now shows its computation
  to whoever reads the network, to the VM's host, and to another caller of
  a TD that serves several, who reads it in when its own answer starts or
  in when the busy 503s stop. It shows the prompt's length, the answer's
  length, whether a turn continued a resident conversation, and where an
  error happened. This is a known weakness, left open by choice and not
  countered (`x0ne-infer/THREAT_MODEL.md`, the row "Network, host or
  another caller of the same TD timing a whole answer";
  `docs/limitations.md`, "A whole answer's time is not padded").

  Measured on an RTX 5090 with Qwen3-8B, the TD's router over an in-memory
  connection, two interleaved runs of each build. One caller, a prompt of
  20 tokens, 20 requests a point: the time to the last byte fell from 1.002
  to 0.015 s at `max_tokens` 1, from 1.001 to 0.162 s at 16, from 1.001 to
  0.630 s at 64 and from 2.601 to 2.512 s at 256 (medians). Sixteen callers
  at once, a prompt of 3827 tokens and 16 tokens asked, on a queue that
  holds them all: all answered in 7.8 s instead of 16.0 s. Sixteen callers
  in a closed loop for 30 s on a queue of 8: 2.05 answers a second instead
  of 0.999, with 42 busy 503s both times. A 404 for a model's name not
  served fell from 1.0015 s to under 0.1 ms, and a 413 for a prompt of
  57237 tokens from 1.0015 and 1.0018 s to 0.051 and 0.067 s (medians of
  20, two runs). Every 200, and each of those two errors, was 16556 bytes before
  and after, a head of 172 and a body of 16384. Not measured: an H100, the
  route through TLS and the relay, the sealed route, and lanes
  (`server::tests::a_whole_answer_leaves_when_it_is_ready`,
  `an_error_of_a_whole_answer_leaves_when_it_is_decided`,
  `a_whole_answer_ends_its_turn_when_it_leaves`,
  `a_whole_answer_gives_its_queue_place_back_when_it_leaves`,
  `e2e_sdk_tests::a_sealed_whole_answer_s_error_leaves_when_it_is_decided`).
- A sealed request is opened at most once while the replay memory holds it
  (2026-12-04). On the caller-sealed route the TD decrypted every copy of a
  request and read its plaintext before its replay memory refused it, and
  the one-second wait of every refusal hid how long that took. With that
  wait gone (the entry above), a carrier that sent a request again would
  have read, in the refusal's time, how long the plaintext took to read.
  The TD now asks the memory for the request's encapsulated key, which the
  wire carries in clear, before it decrypts anything
  (`x0ne_sdk::e2e::Gateway::open_once`, `open_stream_once`): a request the
  memory holds is refused by one lookup. The memory holds a request from
  the moment it authenticates, answered or refused; a request of which
  nothing authenticates leaves nothing behind, so an altered copy does not
  keep the original from opening. Two exceptions, both within the power of a
  carrier, which can drop a request anyway: a chunked copy cut or altered
  after its first authentic chunk is held as opened, and its date is not
  judged: the original is refused while the memory holds its key, for two
  windows, and its date decides after that, so an original dated more than
  a window ahead of the highest time the TD's clock had shown when the copy
  came can still open then; and while an altered copy is still being
  decrypted, every copy
  of the original is refused: once that copy's reservation is dropped, the
  same bytes can open, if their date is still in the window and the other
  checks pass. An entry is held for two windows, 240 s, counted from its
  reservation, on both the highest time the TD's clock has shown and the
  guest's monotonic clock; a reservation carries a ticket, so a copy that
  fails late forgets only its own entry. Past the hold the same bytes are
  decrypted again, at most once per two windows, and a request that was
  admitted is then refused by its date, which is judged on the request's
  control data and headers before its content, its length or its padding is
  read. A request still gets one answer at most: the high-water clock alone
  carries that. Entries past the hold are dropped when one is added; the
  table holds 65 536 and refuses new requests when full, which about 273
  sealed requests a second, sustained, would reach (65 536 over 240 s; not
  measured).

  As of 2026-12-04 the rate of the guest's monotonic clock is not protected
  from the host: the TD's kernel takes its clock calibration from the
  hypervisor, so the host can make that clock run fast (deduced from the
  kernel's source, not measured on a TD). That raises how often the same
  bytes are decrypted again, not what is answered nor what of a body is
  read. The serving lease counts its 24 h on the same clock
  (`x0ne-infer/THREAT_MODEL.md`, item 10).

  Measured on one host, CPU only, the gateway alone, requests padded to the
  4 MiB bucket, 200 samples a series, two interleaved runs of each build. A
  replay's refusal took 2.4 to 2.9 ms (medians: 2.41 to 2.47 ms for 1 KiB
  of content, 2.85 to 2.92 ms for 3 MiB) and takes about 50 ns for both,
  with 2 or 10 002 entries held. A request reopened past its hold with a
  stale date was refused 0.449 ms later for 3 MiB of content than for 1 KiB
  (2.950 against 2.501 ms, and 2.941 against 2.492 ms); now there is no
  difference beyond the spread (0.0001 and 0.0025 ms between the medians,
  for 0.03 and 0.26 ms from the median to the 95th centile). Not measured:
  the route under TLS, an H100's host, another bucket.
- The padding of a sealed request is read whole (2026-12-04,
  `x0ne_sdk::bhttp`). The check that the bytes after a Binary HTTP message
  are zeros read the padding alone and stopped at the first byte that was
  not zero; it now reads every byte of the message, those before the padding
  masked out, with no branch on a byte, so its time follows the bucket and
  not the padding's length. That holds on the path that refuses as on the
  one that accepts: the offset a refusal names, of the first byte that is
  not zero, is kept by masks in the same pass (2026-12-05; a search that
  stopped at that byte until then). A refusal of trailers or of a message
  cut short is given before the scan. Checked on the object code of the
  release profile as shipped (2026-12-05:
  `cargo build --release -p x0ne-sdk --lib` with no override, so its default
  of 16 codegen units; x86-64, rustc 1.98.1), disassembled, in
  `Reader::finish` and in the copy of it inlined in
  `Request::decode_content`, which the TD runs on a sealed request's body:
  the loop loads every byte, two a turn, zeroes those before the padding and
  keeps the offset by conditional moves; its jumps are the loop's count and,
  after it, whether that count is odd; before it, past the trailers' check,
  those of `finish` are on the length only: whether it is 0 or 1. A build of
  one codegen unit gives `Reader::finish` the same loop (2026-12-05). Not
  checked: another target or compiler version. The TD's build compiles
  x0ne-sdk from the same source and release profile (deduced, not read in a
  binary). The body's reading still follows its length, once per request.
- The fuzz target `sealed_request` drives the TD's path (2026-12-04): it
  passes the sealed bytes of its cases through `Gateway::open_once` and
  `open_stream_once` on one replay memory, and holds that they open as they
  do without the memory, are held once they authenticate, and are refused
  as a replay when sent again, which leaves the memory as it was
  (`fuzz/README.md`). Run once for 300 s with cargo-fuzz 0.13.2 on a
  nightly toolchain: 143 730 runs, no crash. The targets run in the fuzz
  workflow; `make ci` does not build them.
- The copy of x0ne Core zeroes a request's client bytes on every way out
  (2026-11-28, 2026-12-01): x0ne Core's files of 2026-12-01 are copied
  (fingerprint `3daa1e3263e0`, `x0ne-core/PROVENANCE.md`). Before, a panic
  inside the prefill of `Engine::session`, before it returned the session,
  skipped its zeroing and left that request's keys, values and logits on
  the GPU and in the page-locked host buffers until a later request was
  zeroed; a device zeroing that failed returned before the host buffers
  were zeroed, and the memory it could not zero was freed as it was when
  the engine was dropped. A copy between the GPU and a page-locked host
  buffer (`HostWords`, `HostFloats`) whose event could not be recorded was
  covered by no event: the buffer could be read or zeroed while the copy
  still ran, and a session's logits stayed readable after its step had
  failed. A copy between the GPU and a caller's buffer (`Arena::write`,
  `Arena::read`: the weights, a request's tokens and position, the token
  ids, logits and routing ids read back) handed that buffer to the driver
  and returned when the drain after it failed, while the copy could still
  read or write it. `Engine::set_decode_attention` and
  `Engine::set_split_merge` captured the decode graph again on an engine
  whose zeroing had failed, and that capture first runs a decode step on
  the client buffers; a capture that failed left the engine unpoisoned,
  and one whose last zeroing failed kept its graph; `x0ne-infer` does not
  call them while it serves. The hooks x0ne Core's tests use to make the
  driver's calls fail were compiled into every build.
  `docs/limitations.md` said a session is zeroed on an error or a panic
  too, which held for a session the caller held, not for that panic. Now
  the session exists before its prefill and its drop zeroes; a panic
  inside a request also poisons the engine, which serves again once
  `Engine::session` has zeroed it; every zeroing is attempted whatever the
  others did; device memory whose zeroing failed is kept, not freed; a
  page-locked host buffer whose copy has no event is read, written and
  zeroed only once the stream is drained, and refused while it cannot be,
  which leaves the engine poisoned; a copy between the GPU and a caller's
  buffer goes through page-locked memory of x0ne Core's own, in parts each
  drained before the next, so the driver is never handed the caller's
  buffer; that memory is zeroed once each copy through it is drained, and
  if that drain fails it is neither used, zeroed nor freed until one
  succeeds, and the request's zeroing, which drains it first, fails until
  then; a session's logits are empty after a failed step; a poisoned
  engine refuses both setters, and a failed capture keeps no graph and
  leaves the engine poisoned; the fault hooks are compiled only with the
  runtime's `fault-hooks` feature, which the tests turn on, and a build of
  `x0ne-infer` with `cuda` that turns it on does not compile (an assertion
  on the runtime's `FAULT_HOOKS` in `x0ne-infer/src/core_backend.rs`); the
  host copies x0ne Core makes of client data are zeroed before they are
  freed (`x0ne-core/runtime/src/wipe.rs`); an error text carries no token
  or value of a request; a size that overflows the kernels' `u32` is
  refused. Two diagnostics that only return a boolean,
  `Engine::client_data_is_zero` and `Engine::host_buffers_are_zero`, still
  copy from the GPU and read the host buffers on a poisoned engine.
- `curve25519-dalek` moves from 5.0.0 to 5.1.0 in the root's and local
  mode's locks (2026-12-01), two days after its release, an exemption from
  the 7-day rule like `url` 2.5.9's: it fixes RUSTSEC-2026-0620, wrong
  results of a scalar multiplication by an attacker-chosen Edwards or
  Ristretto point on the crate's AVX-512 backend (`x25519-dalek`'s x-only
  multiplication is not affected; for `ed25519-dalek` the advisory's worst
  case is a valid signature under an attacker-chosen key found invalid).
  In 5.0.0 that backend is chosen only when the crate is built with
  `--cfg curve25519_dalek_backend="avx512"` or with the `avx512ifma` and
  `avx512vl` target features (`-C target-cpu=native` on such a CPU). No
  build script, workflow or Cargo configuration of this repository sets
  them, and `ci/release-env.sh` refuses `RUSTFLAGS`: the binaries built so
  far used another backend. Measured on 2026-12-02 on the builds `make ci`
  made of 5.0.0 for the root's workspace, on a CPU that has both features:
  the crate's build script printed `curve25519_dalek_backend="simd"` in each
  of its four target directories, and the crate's release build holds no
  AVX-512 IFMA instruction (`objdump -d`: no `vpmadd52`). `make ci` refused
  5.0.0 in steps deny and local once the RustSec database listed it.
  `curve25519-dalek` uses no `getrandom`, in 5.0.0 as in 5.1.0; the same
  move took `tempfile`'s `getrandom` back from 0.4.3 to 0.3.4, two versions
  its manifest allows and both already in the locks. Since 2026-12-02 the
  manifests of `x0ne-infer` and `x0ne-sdk` ask for 5.1.0 at least, so a lock
  made again from them cannot go back to 5.0.0.
- A lease that ends while a generation runs stops it unsigned
  (2026-11-28). The key-release lease, and the platform's standing judged
  with it, were checked when a request was admitted and when it took the
  model, not while it ran: a generation begun just before the lease ended
  ran to its end and its answer was signed, its receipt issued after the
  lease. The lease is now judged again at every step of the generation and
  once it is done, and a receipt leaves only if the lease is judged live
  immediately before its signature and again immediately after it. Nothing
  bounds the time between the two judgments: a standing that went stale
  and was renewed in it is not seen, while the lease's end and a standing
  lost to a verdict are. A lease that ends once the signed answer is being
  written out does not recall it. A whole answer, or a stream before its
  start, gets the 503 a request gets once the lease has ended; a stream
  past its start ends with the `generation failed` error event after the
  text it has sent, and without a receipt
  (`server::tests::a_lease_that_ends_during_a_stream_ends_it_unsigned`).
  A backend whose generation does not read its sink at each step runs to
  its end, and is then refused.
- The Engine's buffers of a request's text are zeroed when dropped
  (2026-11-28): the rendered prompt and its ids, the messages of a request
  and of a whole answer, the rows of logits copied to mask or to sample,
  the sampler's probabilities, the generated ids and text, the text held
  back for stop sequences, the decoded answer, and a stream's pending text
  and frames. A buffer that grows zeroes the allocation it leaves. They
  were freed as they were. `x0ne-infer/tests/wipe_on_drop.rs` reads every
  block freed while they run; `docs/limitations.md` lists the copies made
  by the code the Engine calls (tokenizer, serde, HTTP and TLS, `rand`),
  which this does not reach.
- `pin-project-lite` moves from 0.2.17 to 0.2.19 in the root's, local
  mode's and fuzz targets' locks (2026-12-03; x0ne Core's lock does not
  hold the crate), hours after its release, an exemption from the 7-day rule like `curve25519-dalek`
  5.1.0's: 0.2.19 came out on 2026-12-02 and its author yanked 0.2.14 to
  0.2.18 the same day, and `cargo deny` refuses a yanked crate
  (`deny.toml`: `yanked = "deny"`). 0.2.19 fixes the macro, which accepted
  `project_replace` together with `PinnedDrop`, an unsound pair
  (taiki-e/pin-project-lite#100), and rejects three more forms that
  `pin-project` rejects. No crate of this repository calls the macro;
  twelve crates of the lock do (among them `axum`, `hyper`, `tokio` and
  `tower`), and all of them build with 0.2.19, which refuses that pair.
  0.2.19's package, read against 0.2.17's, changes the macros, their
  documentation and tests, and a development dependency; it has no build
  script. No other crate of the lock moves. `THIRD_PARTY_LICENSES.html` is
  regenerated: it names 0.2.19, and `curve25519-dalek` 5.1.0, where it
  still named 5.0.0, with the copyright line 5.1.0's license adds.
- `serde`, `serde_core` and `serde_derive` move from 1.0.229 to 1.0.230 in
  the root's, local mode's, fuzz targets' and `x0ne-core`'s locks
  (2026-12-09), hours after their release, an exemption from the 7-day
  rule like `pin-project-lite` 0.2.19's: 1.0.230 came out on 2026-12-08 at
  22:29 UTC, and 1.0.229 was yanked by its author the same day, cause not
  stated; `cargo deny` refuses a yanked crate (`deny.toml`:
  `yanked = "deny"`). No advisory names 1.0.229. The packages of 1.0.230,
  read against those of 1.0.229, raise the Rust version `serde` and
  `serde_core` declare to 1.71, the one `serde_derive` already declared;
  take out of their build scripts the settings for compilers older than
  that, and add nothing to them; and drop `#[automatically_derived]` from
  the inherent impls the derive writes for a remote type, which no crate
  of this repository derives. Their dependencies are the same, so each
  entry of the locks changes only in version and checksum, and no other
  crate moves. `THIRD_PARTY_LICENSES.html` is regenerated: it names
  1.0.230.
- A witness named as the log is refused (2026-11-26): a cosignature/v1 key
  that carries the log's origin as its name, with a key of its own, was
  taken as a witness by `transparency::pinned_shape` (a build's pin,
  `x0ne-engine-tlog check-log-pin`), by `scripts/pin-transparency-log.sh`
  and by `x0ne-engine-tlog cosign` and `add-cosignatures`. The tool tells
  the log's signature from a cosignature by the name, so a checkpoint
  cosigned by that witness met its quorum and `prove` still answered "no
  cosignature yet": no proof could be published. No forged proof passed.
  All of them now refuse the key and say a witness is named by its own
  key; `prove` and `witness-request` refuse a checkpoint that already
  holds a cosignature under the log's name, and say so.
- `scripts/pin-archive-key.sh` and `scripts/pin-transparency-log.sh` write
  only in directories of the user running them (2026-11-25): the top of the
  tree and each directory below it down to a file written must belong to
  that user and be writable by neither group nor others, or the script
  refuses and writes nothing. The directories above it
  count too, from `/` down: each must belong to root or to that user and be
  writable by neither group nor others, unless it is sticky and the next
  one on the way belongs to that user or to root (a tree under `/tmp`);
  another account that could rename one of them could put a second clone in
  the place of the first after its files were compared. One refusal, at
  the start of the run, names every directory of that user left writable by
  group or others (above the tree, the tree, its `.git`, those down to each
  file written) with the one `chmod` command that closes them, and
  `docs/cloud.md` says how to make a tree that passes ("The tree of a
  pin"). The tree is taken by its physical path. The run holds the
  top of the tree open and looks that the path still leads to it before it
  compares the tree with `HEAD`, before it checks the paths it will write,
  before each temporary and before each rename, and at no other step; a
  path that is a link, or
  holds a control character, is refused. The scripts open files by their
  path, and the check of a path was followed by a write another account
  could redirect in a directory it could write to; the same user still can.
  One pin runs at a time on a tree: a run holds a lock on `pin.lock` in the
  tree's git directory from its first check to its last rename, and a
  second run is refused (that directory is the tree's own `.git`, held to
  the same rule, owner and mode, before the lock is opened; a linked
  worktree or a separate git directory is refused, since nothing looks at
  the directories above a git directory elsewhere). No pin without the
  lock: a tree git
  does not answer for, or whose path holds a newline, is refused, where the
  lock used to be skipped without a word; two runs used to pass the same
  checks and write over each other. A write or a rename that fails stops
  the run, which removes the temporaries it made and names them (one in a
  tree moved away meanwhile, through the directory the run holds open); one
  whose name holds another file by then is named and left. One used to stay as
  `<file>.pin-tmp` and refuse the next run. A file written is 0644 when it
  is new, and loses the write bits of group and others when it replaces
  one, whatever the umask: under a umask of 002 the pinned keyring was 0664
  until it was committed.
- `scripts/pin-archive-key.sh` and `scripts/pin-transparency-log.sh` read
  each file once and write in two phases (2026-11-28). A text they rewrite
  was read again after its comparison with `HEAD`: a file its group could
  write to could change in between, and the change was kept. The bytes
  compared are now the bytes rewritten, and a file they read that belongs
  to another user, or that group or others can write to, is refused and
  named with the `chmod` command that closes it. The files were renamed one
  by one as they were written: a write that failed midway left a tree half
  pinned, which the next run refused. Every temporary is now written and
  flushed first, then each is renamed: a failure or a signal before the
  first rename leaves the tree as it was, a signal while the files are
  renamed waits for the last rename, and a failure after the first rename
  names the files replaced and the commands, for one shell, that restore
  them. The claim register reads a value of the ceremony where a text
  writes it byte for byte: a tiles location or a key written in another
  case was read as the pinned one.
- A pinned log's tile location is one a client can ask (2026-11-25):
  `transparency::https_location` reads it, without the network, for
  `transparency::pinned`, for the tile client and for `x0ne-engine-tlog
  check-log-pin`. In the relay and in that tool it parses the location with
  the parser the client's requests go through, then applies x0ne's rules:
  `https://`, a host the parser reads as it is written (one ending in a
  number is an IPv4 address of four decimal parts), a port from 1 to 65535
  when one is given, no credentials, query or fragment. The SDK carries
  neither that client nor that parser and applies the rules on the text
  alone. `scripts/pin-transparency-log.sh` reads the location with a
  pattern of its own, a first filter (it lets `https://256.0.0.1/`
  through); `check-log-pin`, which it runs before it writes anything,
  decides. Before, `https://host:99999/` was pinned: the build accepted it
  and no request to it could be made.
- A build refuses a transparency log whose origin or a witness of which
  says REHEARSAL, in any case (2026-11-26, `transparency::pinned`), as it
  refuses a REHEARSAL archive key. Only `scripts/pin-transparency-log.sh`
  kept a rehearsal log out of a tree; with `ALLOW_REHEARSAL_LOG=1` it still
  pins one in a throwaway clone, where `x0ne-engine-tlog check-log-pin` and
  the test the script writes still pass (`transparency::pinned_shape`), and
  a build of that tree trusts no image. The script says so and no longer
  sends a rehearsal on to `make ci`. For a log that is not a rehearsal's,
  the test the script writes asserts `transparency::pinned`, the reader a
  build uses.
- A build refuses an archive key whose user ID says REHEARSAL, in any case,
  as it refuses TEST (2026-11-25, `archive_key::pinned`). Only
  `scripts/pin-archive-key.sh` kept a rehearsal key out of a tree; with
  `ALLOW_REHEARSAL_KEY=1` it still pins one in a throwaway clone, and the
  script's own check and the test it writes still pass there
  (`archive_key::pinned_at`), but a build of that tree trusts no image
  signed by that key.
- `x0ne-engine-tlog keygen` writes a secret key through no symbolic link
  (2026-11-25): the directory of `<secret-file>` is opened one name at a
  time, none through a link, and the key is created in it; a link anywhere
  in the path is refused (exit 1) and named, with nothing written. Before,
  only the file's own name was protected: a directory of the path that was
  a link, on a medium used before, took the unencrypted key wherever the
  link led.
- `scripts/pin-transparency-log.sh` runs the Engine's reader on the pin
  file before anything is written (2026-11-25): the new `x0ne-engine-tlog
  check-log-pin <log.pin>` (`transparency::pinned_shape`), which refuses
  what a build that pins the file would refuse, a key that is not a point
  of the curve included, less one refusal: a build also refuses a
  REHEARSAL name. Before, the script checked a key's encoding, type and key
  ID only, and wrote a pin whose build then refused every reference. The
  script takes only the one verdict line that names the SHA-256 of the
  bytes it read, the origin, the number of witnesses, the quorum and the
  age it read from them, and the commit the binary was built from, which
  must be the tree's `HEAD`, a git tree whose tracked files are those of
  `HEAD`: the same binary and the same comparison as
  `scripts/pin-archive-key.sh` (`scripts/pin-tree.pl`). So the tree that
  pins the archive key is committed, and `x0ne-engine-tlog` built from that
  commit, before the log is pinned.
- A transparency log pin whose quorum leaves a checkpoint no room for the
  log's own signature is refused (2026-11-25): a checkpoint carries at most
  32 signature lines (`tlog::MAX_SIGNATURES`), so `transparency::pinned`
  (a release build's pin, `x0ne-engine-tlog verify`) and
  `scripts/pin-transparency-log.sh` take a quorum of 31 at most. Before, a
  quorum of 32 of 32 witnesses could be pinned, and no checkpoint meeting
  it would parse.
- `x0ne-engine-tlog append` appends with the key that signed the log's
  checkpoint and no other (2026-11-25): before anything is written, the
  checkpoint on disk must verify under the secret key given, or the append
  is refused (exit 1) and the log is left as it was. Before, only the key's
  name was compared with the log's origin, so a second key made under the
  same origin appended and signed a checkpoint that the witnesses and the
  relays pinning the first key refuse.
- `scripts/pin-archive-key.sh` refuses, before anything is written, a
  keyring that is not the shape the signing ceremony makes (2026-11-25):
  one Ed25519 subkey with one binding signature by the primary for signing
  (key flags), a back-signature by the subkey, the subkey and its binding
  alive through `PIN_DATE`, the primary too by its newest self-signature on
  a user ID, and no revocation. Pin the export made at generation: a
  keyring exported after a change of expiry (a second binding), a rotation
  or a revocation is refused. The script checks packets, issuers, flags,
  dates and the 16-bit digest prefix of each self-signature, binding and
  back-signature. Then, still before anything is written, it runs the
  Engine's check of a key to pin on a private copy of the bytes it read,
  the ones it writes (a keyring file replaced meanwhile changes neither;
  the copy is made once the script's own refusals are passed, so a keyring
  it refuses, a secret one first, reaches no file), the new
  `x0ne-engine-tlog check-archive-key <keyring> <fingerprint> <YYYY-MM-DD>`
  (`archive_key::pinned_at`), stricter than the reader of a release relay:
  every signature packet of the keyring verified and none made by another
  key (`openpgp::Cert::parse_strict`: a certification of the user ID by
  another key, or one that does not verify, is refused there, where the
  run-time reader skips it), the back-signature embedded in the signing
  subkey's binding verified (an embedded signature anywhere else is not
  read), and the key valid at the end of `PIN_DATE` as the relay judges a
  signature made then, its primary neither revoked nor expired, a
  direct-key signature included, and a signing subkey live. Any failure is
  a refusal (exit 1). The script runs `target/release/x0ne-engine-tlog` of
  the tree it pins, or, when the tree has none, the build
  `X0NE_ENGINE_TLOG` names, never one found on the `PATH` (a name without a
  directory is a file of the current directory); it takes only the one
  verdict line that names the fingerprint and `PIN_DATE` given (a program
  that exits 0 and says nothing, or clears another key, is refused), the
  live signing subkey, which must be the subkey the script read in the
  keyring (an echo of the script's arguments does not know it), and the
  commit the binary was built from, which must be the tree's `HEAD`. That
  commit is the `X0NE_GIT_SHA` of the build, set by whoever builds it: the
  script compares the name, it does not rebuild. A build that names no
  commit, a directory that is not the top of a git tree, and a tree whose
  tracked files are not those of `HEAD` are refused. The script makes that
  comparison itself (`scripts/pin-tree.pl`), not `git status`: the index
  must hold the entries of `HEAD`'s tree and no other, and each file of
  that tree must be on disk with the same bytes, executable bit or link
  target, read and hashed by the script. Git only names `HEAD`, its tree
  and the index (2.32 or later), with every inherited `GIT_*` variable
  dropped, the system's and the user's configuration unread and the index
  not rewritten. A repository that holds a replace ref is refused (git is
  told to leave them, but before git 2.43 the repository's configuration
  turns them back on), and so are a tree that belongs to another user (the
  user's `safe.directory` is not read) and a link in place of a directory
  of the tree; the files the script writes are reached through no symbolic
  link either, each through a new temporary beside it (`<file>.pin-tmp`,
  created, never followed; one that exists is refused, with nothing
  written). No filter, attribute, file-mode setting or mark on an index
  entry (assume-unchanged, skip-worktree) takes part. Files git does not
  track or ignores are not compared, and the repository's own configuration
  and objects are git's to read. The test the script writes runs the same
  check (`archive_key::pinned_at`, at the end of `PIN_DATE`), so `make ci`
  on the pinned tree repeats it. `archive_key::pinned`, which a release
  build reads the keyring through, now refuses a keyring without a signing
  subkey (bound for signing, signed back, not revoked, as `openpgp::Cert`
  verifies them). Before, a keyring stripped of its subkey and binding, the
  primary, its user ID and self-signature kept, passed the script: same
  fingerprint, no TEST; and a keyring whose signatures did not verify, or
  whose primary a direct-key signature expired before `PIN_DATE`, was
  written and refused only later, by `make ci` or by the relay.
- `x0ne-engine-tlog` writes a log only from its current state
  (2026-11-25): `append` and `add-cosignatures` hold an exclusive lock on
  `<log-dir>/.lock`, a file they create in the log directory and keep, and
  compare the checkpoint on disk with the one they read; a write made from
  an older copy of the log is refused (exit 1) with nothing written. Before,
  an `add-cosignatures` still reading its standard input while an `append`
  grew the log wrote back the older checkpoint, taking the log back, and two
  appends from the same size sent at once could both write, leaving tiles
  and a checkpoint of different histories. A lock file that is not a
  regular file of the user running the tool is refused. The lock file is
  not part of the published log: serve or copy the directory without it.
- `x0ne-engine-tlog cosign` cosigns one history of a log (2026-11-25): it
  reads its state file, checks the request against it and replaces it
  under an exclusive lock on `<state file>.lock`, a file it creates next to
  the state and keeps. Of two requests from the same size that grow the log
  differently, sent at once, one is cosigned and the other refused with
  409. Before, both were checked against the old state, and the state kept
  could be the checkpoint of the request not cosigned. The state file is
  named through its directory's real path; one that is a symbolic link is
  refused, as is a lock file that is not a regular file of the user running
  the tool, so one state has one lock. The new state is synced to disk,
  file and directory, and a directory made for it in its parent, before the
  cosignature is printed; the log's tiles and checkpoint are synced the same
  way, each before the next is written. Each file is written to a new
  temporary beside it (one left there is removed, never followed): before,
  a symbolic link planted at `<state file>.tmp` or `<log>/checkpoint.tmp`
  had the next write go to the file it named.
- Under `--egress-socket`, x0ne-infer in cloud mode downloads nothing
  (2026-11-25): it reads the catalog model and the owner's sealed file from
  `--model-store`, each checked there as before against the catalog's
  digests and pin or the config's SHA-256. A model or sealed file missing
  from the store, or not the one pinned, exits 96 with a message that says
  which (missing, incomplete, damaged, or another revision) and names
  `x0ne-infer fetch`, before any lock is taken or anything is written in the
  store. The store is filled by a new sub-command, `x0ne-infer fetch
  --cloud-config <file> [--model-store <dir>] [--catalog-endpoint <url>]`:
  it downloads the model the config names, by the same code and to the same
  layout as cloud mode's own pull (for sealed weights, the base model's
  files and, when the config names a source, the sealed file), then exits.
  It collects no evidence and attests nothing. Its exit codes: 2 command
  line, 95 cloud config invalid, 96 model unavailable, 71 unreadable, 72
  index and shards disagree, 77 not the pinned bytes. Without
  `--egress-socket`, cloud mode downloads the model after the attestation,
  as before.
- x0ne-infer has a sub-command, `x0ne-infer egress [--nras-key-file
  <file>]` (2026-11-24): the egress process that `--egress-socket` sends
  the attestation calls to. It serves on the Unix socket systemd passes it
  (fd 3, `LISTEN_PID`, `LISTEN_FDS=1`) a closed table of six routes, NVIDIA
  NRAS's attest call and JWKS, Intel PCS's tcbInfo, QE identity and PCK
  CRL, and the CRL of Intel's root CA, each matched whole on its path, its
  method and its query. Any other request is refused (404, 405, 400, 413)
  and reaches no upstream. No header of a request is forwarded; the NVIDIA
  key, when the process holds one, goes as a Bearer on the attest call
  only. An answer keeps its status, `Content-Type`, `Date` and the three
  PCS issuer-chain headers, and a body of at most 4 MiB, as received and again as sent after the
  redaction (over it, 502 and no byte of the body); an answer with a
  `Content-Encoding` other than `identity`, or a `Transfer-Encoding`
  other than `chunked` listed once, is refused (502) and none of its body
  passes. While the process holds a key, the key is replaced in every
  answer, its body and its kept header values, on every route and every
  status; only the exact key string is replaced, on bytes: every other
  byte, UTF-8 or not, passes as it was. Without a key, NRAS's 401
  or 403 becomes a 502: x0ne-infer then exits 75, which a later start may
  pass, not 103, final, for a key it never sent. The upstream calls are
  https only, follow no redirect, take no proxy from the environment and
  give up after 25 s (504). What a caller of the socket holds is bounded:
  a request head must arrive within 10 s of the connection's accept or of
  the answer before, else the connection is closed; its body within 10 s
  more, else 408; and a connection is closed 50 s after its accept
  whatever it is doing, an answer its caller does not read included. At
  most 16 connections are served at once; the next ones wait in the
  socket's backlog, not yet accepted, until one closes. Exit codes: 2
  command line, 101 key file, 105 no listening socket from systemd, 106
  server error. Without the sub-command x0ne-infer is unchanged.
- x0ne-infer takes `--egress-socket <path>` (2026-11-24): its attestation
  calls, to NVIDIA NRAS, Intel PCS and Intel's root CA CRL, all go to the
  process listening on that Unix socket, whatever host their URL names, at
  start-up and in the hourly re-check of the platform's standing. No name
  is resolved and no TCP connection is opened for them, no proxy of the
  environment applies, and a redirect is not followed. The flag needs an
  absolute path and is refused with `--nras-url`, `--nras-jwks-url`,
  `--pcs-url`, `--root-crl-url`, `--nras-key-file` and
  `--catalog-endpoint`. The model download is not one of these calls.
  Without the flag nothing changes: each call dials its host, as before.
- The cloud TD keeps no queue (2026-11-23): one answer runs, and a request
  that finds the model taken, or a stream request that finds its two stream
  bodies open, gets a 503 at once with `Retry-After: 5` and `code: "busy"`
  (`server::BUSY_CODE`, also on the TD served directly when its queue is
  full). Its message names no count, so it reads the same for one place or
  many; it used to count the requests in flight. On the caller-sealed path
  (`/v2/e2e/chat`) this 503 is plain and comes before the request is
  opened: it depends on the model and the count of open streams, not on
  what was sealed. A chunked sealed
  request that found the two stream bodies open used to get its refusal
  sealed inside a 200 of 16 chunks, which held the model 16 ticks and which
  neither the relay nor a gateway could read or retry; it now gets the busy
  503 at once, and as it was neither opened nor counted against replay, the
  same sealed bytes are served once a stream place is free (tested on the
  simulated TD and through the relay,
  `cloud_e2e_tests::a_full_set_of_open_streams_is_busy_on_the_sealed_route_too`).
  Until now a request queued behind another started when the other's turn
  ended, so its own 200, end and count of chunks followed the other's
  length: of two short sealed streams asked together, the second took 32
  chunks instead of 16 (2026-10-30). Measured on the simulated TD with a
  scripted model at T = 100 ms: a sealed stream asked alone and the same
  stream with another sent 0, 50 or 100 ms after it took the model end
  alike (16 chunks, head and end within half a tick), the other getting the
  busy 503 before its first tick; of two sent together, one takes 16 chunks
  and the other the busy 503. The relay waits for its local callers and
  sends a busy request again ("Changed", below): they get this 503 only
  once that wait runs out, whatever the size of the request (2026-11-24,
  below). The busy 503s still tell another caller of the TD that an answer
  runs and when its turn ends.
  `x0ne-infer --cloud-config` refuses a `--max-queue` above 0 (exit 2, the
  value not printed); `--max-queue` is for the TD served directly in plain
  HTTP, which keeps its queue. The cloud TD's quote limits no longer follow
  `--max-queue`: they are `QuoteLimits::default()`, 8 waiting and a burst
  of 10, what the default `--max-queue` 8 gave.
- The cloud TD, and the TD served directly in plain HTTP when its queue is
  full, read a busy request's body and drop it before the busy 503 leaves
  (2026-11-24), nothing of it parsed, logged or kept, so that the
  connection takes the next request (`server::BUSY_BODY_DRAIN`). The 503
  itself does not change: its status, headers and text are the same. The
  body is read up to the route's limit, 2 MiB on `/v1/chat/completions`
  and the largest chunked sealed request on `/v2/e2e/chat`, and for 30 s
  at most, the time a request let in has for its body: a busy answer cuts
  no body the TD would have read had the model been free. A body declared
  past that limit gets the same 503 unread and a slower one the same 503
  at 30 s, and their connection closes. Until now the 503 left the body
  unread, and the TD's HTTP server closed the connection whenever the body
  was not already in: the relay, which sends a busy request again, opened
  and attested a new connection each time. Measured in the lab before the
  change at the production tick (T = 100 ms), the model held about 2 s by
  another caller of the TD: a whole sealed request in the 1 MiB bucket
  carried to the TD at 4 MiB/s took eleven TLS handshakes and ten session
  quotes, until the TD's quote limits refused the next, and its caller got
  a 503 without the busy code after 1.26 s; a question of 300 KiB on `/v1`
  the same, after 1.22 s. Now, at the same tick, both are answered, at
  most one more handshake and one more quote taken
  (`cloud_e2e_tests::a_large_sealed_request_sent_again_over_a_slow_uplink_keeps_its_connection`,
  `cloud_e2e_tests::a_large_question_sent_again_while_the_td_is_busy_keeps_its_connection`),
  and, also at the production tick, a sealed body of 3 MiB answered busy
  leaves its connection open for the next request
  (`cloud_e2e_tests::a_busy_sealed_request_is_read_up_to_the_sealed_routes_limit`).
  On the plain-HTTP server's routes with no place free, a body of 1 MiB
  answered busy leaves its connection open for the next request
  (`server::tests::a_busy_answer_reads_the_body_and_keeps_the_connection`),
  and, with the clock paused, a body that sends 1 KiB of a declared 1 MiB
  and then nothing gets the busy 503 30 s after its head, one declared at
  3 MiB gets it at once, and both connections close after it
  (`server::tests::a_busy_answer_reads_a_body_for_its_time_and_up_to_its_limit_only`).
  The connection and task of a busy answer are held while its body comes
  in; the model's place is not. At most 16 bodies are read so at once on
  one server (`server::BUSY_DRAINS_AT_MOST`): past that, the busy 503
  leaves at once, the body unread, and the connection closes, as before.
  Tested on the plain-HTTP server's routes with the cloud TD's admission,
  the bound set to 2, at T = 5 ms: while two stalled bodies are read, two
  more busy requests get the 503 at once and their connections close, and
  a request sent once the model is free is answered while the two are
  still read
  (`server::tests::busy_answers_read_a_few_bodies_at_once_and_hold_no_place_of_the_model`).
  The TD's TLS connections as a whole are still not counted: it bounds the
  handshakes in flight (`--max-handshakes`, 256 by default), not the
  connections they open.
- On the cloud TD a `/v1` stream's 200 leaves a tick after the request,
  whatever the model does before it starts (2026-11-24). It used to leave
  once the generation started: the 200 of a generation that started 700 ms
  late left at 700 ms. Until the generation starts, the frames are the
  stream's padding comments. A refusal found in the model's turn (a prompt
  past the context, a lease expired at the model, a failure or a panic
  before the generation starts) is now the stream's last event,
  `{"error": {...}, "x0ne_status": <status>}`, OpenAI's four keys and the
  status it had, in a stream's 16 KiB last frame at a size of frames; it
  used to be a padded HTTP status, which told a refusal from a stream. The
  relay answers its caller with that status and error, as before, and its
  own 200 now comes once the TD's first chunk is checked; the same event
  after a chunk, or with a status that is not a 4xx or 5xx, is a protocol
  error and the session stops. While the relay waits for that first chunk
  it looks at its caller every 100 ms: a caller who has left is let go,
  the TD's stream closed and the turn freed. Tested in the lab at the
  production tick, the TD's model starting 2 s late: a caller who waits
  400 ms after the TD took its stream, then reads nothing for 100 ms and
  closes its connection, has the relay close its connection to the TD
  within 250 ms of that close, and a whole question asked then reaches
  the TD within 1 s
  (`cloud_e2e_tests::a_caller_who_leaves_a_stream_before_its_first_event_frees_the_turn`).
  Tested on the simulated TD: at T = 100 ms, a
  generation that starts 700 ms late sends its 200 within half a tick of
  100 ms, as one that starts at once; at T = 5 ms, a prompt past the
  context gets the same 413, `code` and `param` through the relay as a
  whole answer, and on the TD a 200 whose frames before the last are a
  successful stream's size and whose last frame is 16 KiB, at the body, not
  on the wire
  (`cloud_e2e_tests::a_cloud_streams_head_leaves_a_tick_after_admission`,
  `a_refusal_in_the_turn_reaches_the_local_caller_as_its_status`). The TD
  served directly in plain HTTP is unchanged: its 200 waits for the
  generation, and a refusal in the turn is an HTTP status
  (`local_mode_keeps_its_head_at_the_first_token`). Compatibility: a relay
  from before reads that last event as an error out of place, so the first
  refusal in the turn of a `/v1` stream gives its caller `stream_protocol`
  after the 200 and stops the session (65), and it passes the TD's busy 503
  on to its callers instead of waiting: deploy the relay with or before the
  TD image. A relay from now passes on the refusals of a TD from before as
  it did: an HTTP status, and a 503 without the busy `code` after one
  attempt.
- THREAT_MODEL: a client who exploits a flaw in the engine is an adversary
  (2026-11-23). It runs code inside the TD with the engine's rights and
  reads what the engine holds, other clients' requests included. The
  image's sandbox bounds what such code can do to the rest of the TD,
  not what it reads or sends: it can return what it reads in the
  answers to its own requests and, the TD's outbound network being
  open in this version, send it to any host. Not countered yet.
- docs/sdk-e2e.md no longer says that the usage record tells the carrier
  nothing of the outcome (2026-11-23). Every record has one size, but the
  carrier reads it: the zero record tells it that the TD refused the chat
  or did not seal its answer whole. "What the record costs" says so.
- docs/fleet-directory.md says when a late 2xx is a failure (2026-11-23):
  only once a `Selector::next` at or past the deadline has failed the
  request. A 2xx reported before that call is `Next::Done`, whatever the
  time of the report, as `fleet::tests` pin
  (`a_2xx_is_judged_at_sealing_time`).
- The Go program that made the Tessera test data
  (`x0ne-infer/tests/tlog/tessera-src`) moves to the latest minor and patch
  versions of its modules that are at least 7 days old (2026-11-23):
  golang.org/x/mod v0.43.0, x/sync v0.25.0, x/exp of 2026-11-13 and
  k8s.io/klog/v2 v2.140.0. github.com/transparency-dev/formats stays at the
  version Tessera v1.0.4 pins, the combination Tessera is tested with, and
  go.opentelemetry.io/auto/sdk at v1.2.1 (v1.2.2 is two days old).
  govulncheck finds nothing against the program. The test data is
  unchanged, measured as for the move below.
- The Go program that made the other transparency-log test data
  (`x0ne-infer/tests/tlog/go-src`) moves to the latest minor and patch
  versions of its modules (2026-11-22): golang.org/x/mod v0.43.0, and
  filippo.io/mldsa v1.0.0, indirect, in place of a pseudo-version of
  2026-02-15; both are more than 7 days old. govulncheck finds nothing
  against the program. Nothing builds or ships it, and the test data is
  unchanged: made again before and after the move, it differs from the
  files kept only by the witness cosignature lines, which carry their time
  (`x0ne-infer/tests/VENDORED.md`).
- The three Rust locks move to the latest versions their manifests allow that
  are at least 7 days old, the rule of `.github/dependabot.yml`, and that move
  no dependency edge (a crate's use of another) across a semver-incompatible
  version (2026-11-23). Each lock starts again from main's and takes these
  moves one by one, `cargo update -p <crate>@<old> --precise <new>`. Two
  versions are exempt from the 7-day rule: `url` 2.5.9, two days old, which
  fixes RUSTSEC-2026-0592, a stack overflow in `Url::origin()` on nested
  `blob:` URLs, and `form_urlencoded` 1.2.3, published with it, which `url`
  2.5.9 requires (^1.2.3). `url` 2.5.8 sat in the root's and local mode's
  locks (x0ne Core's has no `url`), and `x0ne-engine-cloud` calls
  `Url::origin()` (`src/http.rs`) on the URLs of its API calls and of their
  errors; `make ci` refused it in steps deny and local once the RustSec
  database listed it (commit 8b75c83 of 2026-11-22). 57 crates move in the
  root's lock, 52 in local mode's and 8 in x0ne Core's (`libc`, `syn` and
  `zerocopy` among them). Fourteen newer versions wait for their seventh day:
  five stop at the newest version old enough (`cc` 1.11.2, `smallvec` 1.16.5,
  `zerocopy` and `zerocopy-derive` 0.8.63, `zeroize` 1.9.1) and nine stay at
  main's (`bytes`, `hashbrown`, `nix`, `pin-project-lite`, `rand_pcg`,
  `regex`, `regex-automata`, `regex-syntax`, `walkdir`). Updates that fix
  nothing stay at main's when they would move an edge to a semver-incompatible
  version: `zip` 9.5.1 (9.6.0 takes `nix` 0.32), `wasip2` 1.0.2 (1.0.4 takes
  `wit-bindgen` 0.57), `hyper-util` 0.1.20 (0.1.21 takes `base64` 0.23),
  `wasm-bindgen` and its macro crates 0.2.117, with `js-sys` and `web-sys`
  0.3.94 and `wasm-bindgen-futures` 0.4.67 (0.2.130 takes `syn` 3), and the
  `toml` of `ohttp` 0.8.0's build script, 0.8.23 (0.9.12 would add `toml` 0.9
  and five crates of its own). `tempfile`'s `getrandom` (0.4) and the
  `windows-sys` of `errno`, `quinn-udp`, `rustix`, `tempfile` and
  `winapi-util` (0.61) stay main's. One crate is added, with no build script
  and no proc-macro: `utf_types` 1.0.0, which `utf8_iter` 1.1.0 now uses. No
  crate left the locks and none changed source. Not taken: the
  semver-incompatible versions (`base64` 0.23, `hpke` 0.15, `rand` 0.10 where
  0.9 is asked, `reqwest` 0.13, `toml` 1), the versions x0ne Core's manifest
  pins exactly (`memmap2` 0.9.11, `serde_json` 1.0.151, `sha2` 0.10.9) and two
  a dependency pins (`generic-array` 0.14.7, `matchit` 0.8.4). `cargo deny
  check`, online against the same database (crates.io index read, yanked
  versions included), passes on the root's and local mode's workspaces with no
  new ignore; `THIRD_PARTY_LICENSES.html` is regenerated.
- SECURITY: the oldest image a release build accepts is 0.2.10
  (2026-11-19): `reference::MIN_IMAGE_VERSION` moves from 0.1 to 0.2.10. A
  reference for an image before it, 0.2.4 to 0.2.9 among them, is refused
  with 89 by the relay and by x0ne-sdk, however it is signed and logged:
  `image.version "0.2.9": below 0.2.10, the oldest image this build
  accepts`. A reference for 0.2.10 or a later image passes this check. The
  loaders hold the floor (`reference::load`, `reference::admit_offline`,
  `snp_reference::load`), after the signature and the log, and take it from
  the key that signed the reference; `reference::parse` reads the format
  and judges no version. A test build that pins the TEST key keeps the
  floor 0.1: the test fixtures name 0.1.0, and the references kept from GCE
  boots (`x0ne-infer/tests/reference/`) name 0.2, 0.2.3 and 0.2.4, which a
  release relay refuses. A release relay of this tree that checks the
  reference's signature, built before the signing ceremony without debug
  assertions and without `test-archive-key`, pins no archive key and refuses
  every reference with 99 before it reads a version.
- The Go program that made the other transparency-log test data
  (`x0ne-infer/tests/tlog/go-src`) moves to golang.org/x/mod v0.40.0 and
  golang.org/x/crypto v0.59.0 (2026-11-17), the first versions the Go
  vulnerability database lists nothing against: it listed GO-2026-6179 and
  GO-2026-6180 against x/mod v0.36.0 and four entries against x/crypto
  v0.52.0, in code this program does not call or build. x/crypto v0.59.0
  requires Go 1.26: the `go` line of its `go.mod` goes from 1.25.0 to
  1.26.0. The test data is unchanged, but for the cosignature lines that
  carry their time (`x0ne-infer/tests/VENDORED.md`). `.github/dependabot.yml`
  reads this module too.
- The Go program that made the Tessera test data
  (`x0ne-infer/tests/tlog/tessera-src`) moves to golang.org/x/crypto v0.59.0
  and golang.org/x/mod v0.40.0 (2026-11-17), the first versions the Go
  vulnerability database lists nothing against. It listed four entries
  against x/crypto v0.52.0, in the `ssh` and `openpgp` packages
  (GO-2026-5932, GO-2026-6303, GO-2026-6354, GO-2026-6355), and two against
  x/mod v0.33.0, in `sumdb` and `sumdb/tlog` (GO-2026-6179, GO-2026-6180);
  the program builds none of those packages. Nothing else moves in its
  `go.mod`, and the test data is unchanged, measured as for the move below.
- The Go program that made the Tessera test data
  (`x0ne-infer/tests/tlog/tessera-src`) moves to go.opentelemetry.io/otel,
  otel/metric and otel/trace v1.47.0 (2026-11-17), past GHSA-q7gw-24fr-5p69
  in otel/trace. Nothing builds or ships that program. otel v1.47.0 requires
  Go 1.26: the `go` line of its `go.mod` goes from 1.25.0 to 1.26.0, with
  logr v1.4.4 and the sibling module otel/log v1.47.0, both indirect. The
  test data is unchanged: made again with Go 1.26.11, before and after the
  move, it differs from the files kept only by the witness cosignature
  lines, which carry the time they are made (`x0ne-infer/tests/VENDORED.md`).
- The `release` job of `.github/workflows/release.yml`, the one that holds
  the token to sign the provenance and to write the draft, runs
  harden-runner with `egress-policy: block` (2026-11-17): it reaches nine
  entries on port 443 and nothing else. The list is what the job reached on
  the release of v0.2.0-beta.7 (run 42494524964, 2026-11-08, the same action
  versions): `github.com`, `api.github.com`, `uploads.github.com`,
  `fulcio.sigstore.dev`, `rekor.sigstore.dev` and GitHub's own Actions
  services. Two of those change name from one run to the next, the runner's
  service and the storage account of the artifacts (eleven accounts on
  fifteen runs of this repository), and are written as the patterns
  `*.actions.githubusercontent.com` and
  `productionresultssa*.blob.core.windows.net`. No release has run with the
  list yet. The four other jobs stay in `audit`: their hosts were not
  measured. `docs/BRANCHING.md` says what a missing host does.
- `rsa` 0.10.0 replaces 0.9.10 in the root's and local mode's locks
  (2026-11-17): RUSTSEC-2023-0071, the Marvin timing sidechannel, is fixed
  there, and its ignore leaves `.cargo/audit.toml`, `deny.toml` and local
  mode's `deny.toml`; `cargo audit` (0.22.2, RustSec database at its commit
  02e2517) finds no vulnerability with nothing ignored. The move adds one
  crate to the locks, `crypto-primes` 0.7.2, which `rsa` uses to generate
  keys and which only the tests call; `pkcs1` goes to 0.8.0, `crypto-bigint`
  to 0.7.11, `spki` to 0.8.1, and thirteen crates of the previous RustCrypto
  generation leave (`num-bigint-dig`, `rand` 0.8, `signature` 2 among them).
  PKCS#1 v1.5 is an opt-in feature of `rsa` 0.10: `pkcs1v15` is on, for the
  NRAS leaf and the OCSP responses. Nothing changes in what is verified: two
  tests added before the move hold real signatures, NVIDIA's leaf under
  intermediate 004 and AMD's ASK certificates, and refuse them with one bit
  flipped. SECURITY.md keeps the paragraph, rewritten;
  `THIRD_PARTY_LICENSES.html` is regenerated.
- `.github/dependabot.yml` covers two manifests it did not read
  (2026-11-17): x0ne Core's workspace (`x0ne-core/Cargo.lock`), in the same
  `cargo` entry as the root so that one proposal moves the two locks, and
  the `go.mod` of the program that made the Tessera test data
  (`x0ne-infer/tests/tlog/tessera-src`, a new `gomod` entry), where GitHub
  had reported an advisory with no proposal to follow. Nothing builds or
  ships that program; a bump there moves `go.mod` and `go.sum`, and the test
  data is not made again by it.
- The root's and local mode's locks move to `quinn-proto` 0.11.19 and
  `quinn-udp` 0.5.16 (2026-11-17), past RUSTSEC-2026-0523, 0524 and 0538,
  which `cargo audit` (cargo-audit 0.22.2, RustSec database at its commit
  02e2517) reported that day and `cargo deny` as configured did not. `quinn`
  is in `Cargo.lock` as an optional dependency of `reqwest` that no feature
  of the workspace enables: `cargo tree --workspace --all-features --target
  all -i` prints nothing for either crate, so no build changes. Only the
  version and the checksum of the two crates moved in each lock.
  SECURITY.md records the run that followed: no vulnerability, the `paste`
  warning. FEATURES.md no longer names the `zip` ignores, removed on
  2026-11-14.
- `deny.toml` and `.cargo/audit.toml` no longer ignore RUSTSEC-2026-0367,
  0368, 0369 and 0429 (2026-11-14): with `zip` 9.5.1 none of them matches,
  and `cargo deny check` passes without them. The two SECURITY.md paragraphs
  that justified them go, and so does the test that held them
  (`security_doc::the_zip_ignores_hold_only_while_nothing_opens_an_archive`).
- candle 0.11.1, the CPU reference of the tests, replaces 0.11.0
  (2026-11-14): candle-core 0.11.0 required `zip` ^8.6, and the lock moves to
  `zip` 9.5.1, past RUSTSEC-2026-0367, 0368, 0369 and 0429 (fixed in 9.0.0)
  and GHSA-m665-v7pm-7grj (fixed in 9.0.5). Neither `zip` nor candle is in a
  build that ships: `cargo tree -e normal -i zip` finds nothing for the
  image's build (features `cuda nvml`) nor for the .deb's, and both builds
  have the same packages before and after (277 and 274). In both, tempfile
  now takes getrandom 0.4.3, already among them, instead of 0.3.4. The
  tests' `tokenizers` is now `x0ne-infer`'s own, 0.23.2, with candle's
  `fancy-regex` feature added, which its default `onig` leaves uncompiled.
- The locks move to rustix 1.1.6 (2026-11-14), the root's, local mode's and
  x0ne-core's, past RUSTSEC-2026-0486 (unsound), which `cargo deny` as configured did not
  report. Given a zero-length buffer, rustix's xattr functions (`getxattr`,
  `listxattr` and their `l` and `f` variants) marked bytes the system never
  wrote as initialized. rustix comes through tempfile, in the served builds
  too; no source of the workspace and no vendored crate calls these
  functions (grep, that day).
- The generator of the Tessera test log, `x0ne-infer/tests/tlog/tessera-src`,
  requires golang.org/x/crypto v0.52.0 and go.opentelemetry.io/otel v1.41.0
  (2026-11-14), past the 13 x/crypto advisories and the otel `baggage` one
  that GitHub reported against v0.48.0 and v1.40.0. It makes test data only,
  and no build of the Engine nor any CI job compiles it; of x/crypto it
  compiles `cryptobyte` alone, not the SSH packages the 13 are about. The log
  in `tests/tlog/tessera` was not made again: a run with the new modules gave
  the same files but for the witness cosignatures, which carry their time
  (`tests/VENDORED.md`).
- `x0ne-engine-proxy` no longer takes a control line it ignores for the
  model key's acceptance (2026-11-10). `x0ne-engine cloud` drives the relay
  with one JSON line per command on its standard input. A line the relay
  ignores (not JSON, another protocol, a `connect` without its boot
  deadline, a second `connect`) that came while the key was being sent
  ended the sending: the key's request was dropped half-way and the relay
  went on as if the TD had accepted the key, "key accepted; waiting for the
  TD to load the model". Such a line that came while the TD's evidence was
  being verified started the verification over. Each of the two steps now
  runs once, to its own result; `stop` and the end of the input end it as
  before.
- x0ne Core refuses a tokenizer in which a marker of the chat template is
  not a special added token, as candle already did, and one that knows
  neither `<|im_end|>` nor `<|endoftext|>` (2026-11-10). As a plain word, a
  marker is text a message can type to forge a turn; without an end token,
  no answer ends before its budget. Both are refused when the model loads,
  naming the tokens.
- The dates of Intel's collateral and of an HTTP `Date` header are digits
  alone, each field in its range (2026-11-10, 2026-11-12). The issue and
  next-update dates of a tcbInfo or a QE identity (`tcb::date_unix`) and the
  `Date` header of Intel's PCS and AMD's KDS answers
  (`remote_verify::parse_http_date`) read each field with `str::parse`,
  which takes a sign: `2026-+1-+1T-1:00:00Z` was a date, and no field was
  held to its range. Both now read their fields with `tcb::date_field`,
  unsigned decimal digits of the field's length, and refuse a month outside
  1 to 12, a day outside 1 to 31, an hour past 23, a minute past 59 and a
  second past 60. A collateral date holding a multi-byte character panicked
  the reader and is refused; a `Date` year of any length was read, and could
  overflow the day count: it is four digits at most. A tcbInfo and a QE identity are
  under Intel's signature; a `Date` header is not.
- Every verifier of a certificate or a CRL compares the `signatureAlgorithm`
  written after the signed part with the one inside it, DER byte for byte,
  parameters included (RFC 5280, 4.1.1.2 and 5.1.1.2; 2026-11-10,
  `pcs::signature_algorithm_repeated`). No signature covers the outer one.
  Intel's (`pcs::verify_cert_signed_by`, `tcb::verify_pck_crl`,
  `tcb::verify_root_crl`) did not compare them; nor did the certificate of a
  delegated OCSP responder (`nras_ocsp.rs`), which travels outside what the
  response's signature covers, nor NVIDIA's NRAS signing leaf (`nras.rs`),
  whose parameters were compared with nothing; the signer of Google's launch
  endorsement (`gce_endorsement.rs`) had its outer algorithm required and its
  signed one not read, though every byte of that certificate is under the
  endorsement's signature. AMD's (`snp.rs`) compared the two as x509-parser
  parses them, which reads neither the tag of the outer `AlgorithmIdentifier`
  nor that of its OID. The certificates and CRLs kept as files in the
  tree (Intel, AMD, NVIDIA, Google) write the two alike.
- The header of a TD quote is checked before its signature section is read
  (2026-11-10). A TD Quote v4 names the kind of key that signs it
  (`att_key_type`, bytes 2 and 3); it was never read, and the signature
  section was taken as an ECDSA P-256 key and signature whatever the header
  said. `tdx_quote::check_header` refuses any value but 2, and any
  `qe_vendor_id` but Intel's, each by name, with the version and the TEE
  type; `tdx_quote::parse` and `pcs::parse_sig_section` call it. Intel's
  own verifier requires these four fields (`Quote::validate` of its
  QuoteVerificationLibrary). The two real quotes of the tree verify as
  before.
- Firmware descriptors are bounded (2026-11-10). `snp_launch::Ovmf::parse`
  took the section count and the section sizes of the `ASEV` descriptor as
  written: a section of 4 GiB is a million page hashes for
  `x0ne-engine snp-measure`. It now refuses more than 64 sections and a
  section of more than 64 MiB, the bounds `tdvf.rs` has. `tdvf.rs` adds a
  section's offset and size in u64: in a 32-bit `usize`, as in x0ne-sdk
  built for wasm32, the sum could wrap below the image's length and pass.
- x0ne Core refuses a hostile `config.json` (2026-11-10): three defects
  fixed in x0ne Core and copied (fingerprint `10d4c8ea7890`,
  `x0ne-core/PROVENANCE.md`), found by the tests of `x0ne-core/oracle`.
  `weights::plan` and `check_config` multiplied sizes with no check, a panic
  with overflow checks and a product that wraps without them: a config whose
  derived sizes overflow is refused when it is parsed, and the products of
  the load are checked. `weights::check` built the names of every layer the
  config states before it looked one up, 1.3 s to refuse 300 000 layers; it
  stops at the first tensor the checkpoint lacks.
- The TD served directly and the relay's local endpoint close a connection
  that sends no request (2026-11-10), as the cloud TD already did:
  `axum::serve` gives hyper no timer, and a connection that sent nothing,
  part of a request line or a head without its end stayed open for as long
  as its peer did. Both are served by `server::serve_http`: a request head
  must be whole within 61 minutes (`server::HEAD_TIMEOUT`) of the accept or
  of the end of the answer before, else the connection is closed. An answer
  is not timed by it. The bound is long so that a client's pool of idle
  connections does not send a request into the close; it bounds how long a
  peer holds a connection, not how many connections it opens.
- A request that holds a queue place has 30 s to send its body
  (`server::BODY_TIMEOUT`, 2026-11-10). The place is taken when the head is
  read: a caller that sent a head and then no body, or a byte at a time,
  held it for as long as it stayed connected, and `--max-queue + 1` such
  callers had every other request told 503. Past 30 s
  `POST /v1/chat/completions` answers 408 in the error shape, padded as any
  refusal of a whole answer, on the TD served directly and on the cloud TD;
  the sealed route (`POST /v2/e2e/chat`) answers its one refusal, the 400
  unchanged; the place is free. A body whole in time is read as before,
  however slowly it came. The relay's local endpoint has no queue and is
  unchanged. Tested in memory with a scripted model and the clock paused.
- `install.sh` asks gh for the build provenance only from gh 2.102.0
  (2026-12-03); it asked from 2.56. Before 2.97.0, gh matched
  `--signer-workflow` as an unescaped regular expression
  ([GHSA-mm27-mwq9-fr5g](https://github.com/cli/cli/security/advisories/GHSA-mm27-mwq9-fr5g)),
  and before 2.102.0 as a prefix of the workflow's identity
  ([GHSA-wjmr-j3rp-mh2g](https://github.com/cli/cli/security/advisories/GHSA-wjmr-j3rp-mh2g)):
  a workflow whose path extends the release workflow's passed. An older gh,
  or one whose version cannot be read (a development build), now counts as
  no gh: the script says the provenance is not checked and
  why, and the signed `SHA256SUMS` stays the check. `docs/install.md` names
  the same floor for the check by hand. The parts of gh's version and the
  release tag are read as ASCII in every locale.

- x0ne-sdk reads a `tlog_consistency` body only up to its cap
  (2026-12-09): 68397 bytes, the `old` line of the largest size, 63 proof
  lines and a note of 64 KiB, the longest a log writes. Before, its lines
  were decoded and kept, then counted against 63, so that a server
  answering with megabytes of valid lines made the chat or a gateway
  decode and hold them before the body failed. A longer body now fails at
  `log-consistency` before a line of it is read; the ABI, `abi::call`
  included, takes the field as the JSON the caller wrote and reads its
  length there before a character of it is unescaped; the 64th proof line
  ends the reading, whatever follows it.

### Changed

- A state of the transparency log that others can write is said to be kept
  (2026-12-09), by the relay, by `x0ne-engine-tlog cosign` and by
  `docs/cloud.md`: it holds the last checkpoint verified, what a fork is
  caught against. The refusal said to remove it, and a removed state begins
  anew, a fork against what was verified before unseen. It now says to
  replace it with a copy made 0600 and new, which no one else can have
  opened, and to check the copy, not the state, which others can still
  write (`new=$(mktemp -- <state>.XXXXXX) && cp -- <state> "$new"`, then
  `mv -- "$new" <state>`), and, to set it aside, to move it, never delete
  it. A state that
  is not a checkpoint is said to be moved aside and kept. A lock is still
  to be removed: it holds nothing.
- Three texts say what is measured (2026-12-09). `docs/limitations.md`: the
  signed distribution still to come is the SDK's (npm, crates.io); the
  client's is in place, `install.sh` refusing a release whose checksum list
  the maintainer did not sign, as the README says. FEATURES: the test entry
  gives no count and no coverage figure, which nothing kept current (it
  said 1,355 tests and 92.58 %); `docs/running.md` gives x0ne-infer's
  count, dated, and `ci/coverage-baseline.json` the coverage.
  `docs/pull-run.md`: the releases up to the tag v0.2.0-beta.7 have no
  `x0ne`; a build of this tree after it has, under the same version.
- The README is shorter (2026-12-09): from 322 lines and 2649 words to about
  90 lines and 600 words, with what the Engine is, the Preview line, the
  install, a quick start, what a session proves and an index of the
  documents. Its details moved: the status and what is left to
  `docs/limitations.md` ("What is left, in full"); the crates table to
  `docs/README.md`; the captured `x0ne` session of `catalog`, `pull`,
  `list`, `verify` and `rm` to `docs/pull-run.md`; the recorded `cloud up`
  session of 2026-10-18 to `docs/hardware-runs.md` ("A recorded session");
  the build from source on Debian 13 to `docs/running.md` ("Built from
  source"), where `install.sh` now sends a platform it does not cover. The
  tests that held those texts in the README hold them in their new files.
  `docs/api.md` says that a `content` given as an array of parts gets a 422.
  `docs/README.md` counts six crates and x0ne Core, where it said five. The
  README links the hosted API (x0ne.co/inference) and the chat
  (inference.x0ne.co/chat).
- `x0ne-infer fetch` hashes each weight file while it downloads
  (2026-12-05). The sha256 of a weight file is taken in order, from byte 0
  up to the first byte range not yet whole, as its ranges are written,
  instead of in one pass over the mapped files once the last file has
  arrived. What is left to hash after the last byte is what came after the
  slowest range, and any part of what came before it that the hash had not
  reached yet: the download does not wait for the hash, which can lag
  behind the bytes written. The hash covers every byte, those a resumed
  download kept included, and is compared to the catalog's before the file
  leaves `partial/`, as for any other file: a file whose bytes differ is
  deleted, nothing is installed, and the fetch exits 96 as before. No byte
  it has hashed is written again: such a write fails the fetch the same
  way and deletes the file. The headers' check (72), the served digest's
  (77) and their codes are unchanged, and the TD that serves maps and
  hashes the installed files again before it serves, as before.
  `x0ne-infer pull` and cloud mode's own pull hash as before
  (`docs/pull-run.md`, step 3).
  Measured on a workstation and not on an H100 in a TD: Qwen3-8B (16.4 GB)
  from a mirror on the loopback held to 63 MB/s a connection, 16
  connections, into a store on disk, three runs of each build, alternated
  with the build before. The time from the last byte sent to the fetch's
  exit fell from 2.82 s to 0.51 s (medians; 2.27 to 3.10 s before, 0.51 to
  0.63 s after); the last byte came at 18.3 s instead of 19.9 s, which is
  within the spread of the runs (17.98 to 24.79 s).
- In cloud mode under `--egress-socket`, x0ne-infer exits 107 when an
  attestation call through the socket connects nowhere (2026-12-01):
  nothing listens on the socket's path (ECONNREFUSED), or nothing is there
  (ENOENT). This holds for NRAS's attest call and JWKS, Intel PCS's
  tcbInfo, QE identity and PCK CRL, and the CRL of Intel's root CA, at
  start-up; such a call exited 75 or 76 before. Every other failure keeps
  its code: an answer of the egress process (its 502 and 504 included), a
  connection reset once made, a socket whose backlog is full (EAGAIN), a
  timeout, and any call without `--egress-socket`. The hourly re-check of
  the platform's standing exits nothing, as before, and outside cloud mode
  the codes are unchanged. `up` counts 107 among the final exits
  (`x0ne-engine-cloud/src/td_console.rs`).
- `up` reads a status block's `egress_socket=` line (2026-12-02): systemd's
  account of the VM's egress socket, which x0ne-OS prints since x0ne-infer
  starts only while that socket listens (`Requisite=`). A block whose
  socket is `ActiveState=failed SubState=failed` ends the wait: `up` prints
  systemd's result for the socket, saves the console, deletes the VM and
  exits 97. Without the line, x0ne-infer's restart failing on that socket
  leaves it `activating` after one restart, a state that ends no wait;
  with `Requires=` before, each restart started the socket again, 10 s
  apart, and x0ne-infer exited 75, which is not final. Either way `up`
  waited to the boot timeout. A block without the line is read as before.
- The decode's residual add and RMSNorm run faster (2026-12-01), with the
  copy of x0ne Core above (`x0ne-core/kernels/cuda/rmsnorm.cu`). A row of
  whole 8-value chunks, at most 8,192 values on 16-byte aligned memory, is
  loaded with 16-byte accesses before any arithmetic and kept in registers;
  its sum of squares keeps the order of the scalar loop, which runs as
  before for any other row. The output has the same bits as before: every
  GPU suite of x0ne Core gives the same measured values. Measured on one
  RTX 5090 and not on an H100 in a TD: Qwen3-8B in BF16, x0ne Core alone
  (`make bench`, its `core` tier), prompts of ids drawn from a fixed seed,
  256 tokens decoded, three runs of three repetitions each, alternated with
  the build before, the median of the three runs' medians. The decode ran
  at 101.96, 97.49 and 88.15 tok/s instead of 99.39, 93.07 and 84.55 after
  prompts of 64, 4,000 and 16,000 tokens; the first token took 0.0112 s,
  0.331 s and 1.707 s instead of 0.0119 s, 0.333 s and 1.716 s. Not
  measured through this Engine's server; the rows are not in this
  repository.
- A dense model's prefill attention runs on the tensor cores (2026-11-28),
  with the copy of x0ne Core above: FlashAttention-2's tiling on
  `mma.sync`, bf16 in, f32 accumulation and softmax, 64 query rows by 64
  keys per tile (`x0ne-core/runtime/src/ops.rs`, `PrefillAttention::Mma`,
  the value of `engine::DEFAULT_PREFILL_ATTENTION`). The decode, and the
  prefill of a mixture of experts, do not change. Measured once, on one
  RTX 5090 and not on an H100 in a TD: Qwen3-8B in BF16, x0ne Core alone
  (`make bench`, its `core` tier), prompts of ids drawn from a fixed seed,
  256 tokens decoded, three runs of three repetitions each, the median of
  the three runs' medians. The first token took 0.333 s instead of
  0.637 s after a 4,000-token prompt and 1.71 s instead of 6.70 s after a
  16,000-token one, 0.012 s after a 64-token one in both; the decode ran
  at 99.4, 93.1 and 84.5 tok/s before, 99.4, 93.1 and 84.6 after. Not
  measured through this
  Engine's server; the rows are not in this repository.
- The relay waits for its local callers instead of passing the TD's busy
  503 on (2026-11-23). It sends their chat requests to the TD one at a
  time, in the order in which their bodies were fully received, whole,
  streamed, sealed whole and sealed chunked alike, each holding its turn
  until its local answer's body ends or its caller leaves. A request
  whose body comes slowly may see a later one go first; its wait still
  counts from its head's arrival. A request the TD answers with a 503 of
  `code: "busy"` is sent again, the same bytes, every 100 ms
  (`local_api::TD_BUSY_RETRY_EVERY`) when its body is 64 KiB or less
  (`local_api::TD_BUSY_LARGE_BODY`); a larger one, since 2026-11-24, 100 ms
  after the first busy answer, then twice the wait before, at most 1 s
  apart (below). A request waits 120 s at most from
  its arrival at the relay (its head's, since 2026-11-24, below), its wait
  for a turn included
  (`local_api::TD_BUSY_WAIT_AT_MOST`), and a sealed request 60 s, half of
  the TD's replay window (`local_api::SEALED_BUSY_WAIT_AT_MOST`,
  `x0ne_sdk::e2e::DEFAULT_WINDOW_SECS`): the TD refuses a sealed request
  dated more than 120 s before its clock with the opaque 400, and the other
  half is left for a caller's clock behind the TD's and the way to it. Then
  its caller gets the TD's busy 503 as before, `Retry-After` and `code`
  kept, or, still waiting for its turn, the same busy 503 from the relay
  (`Retry-After: 5`, `code: "busy"`), and the session goes on; no send
  starts once the wait has run out. Any other 503 is passed on after one
  attempt. A request whose caller the relay has seen hang up while it
  waits is not handed to a connection to the TD, and the next one goes
  (since 2026-11-25 while a connection is attested for a send too,
  below). Tested in the lab: eight local requests at once, whole and
  streamed, are all answered with a verified receipt, never two at the
  TD's chat routes at once, and the session is kept
  (`cloud_e2e_tests::eight_local_callers_at_once_are_all_answered`); a
  whole question whose caller leaves while it waits never reaches the TD,
  and the next caller is answered
  (`cloud_e2e_tests::a_caller_who_leaves_while_waiting_frees_its_place`);
  a 503 without the busy code reaches the caller after one attempt on each
  of the four paths (`cloud_e2e_tests::only_busy_is_retried`); with the
  wait shortened to 300 ms and the model held by another caller of the TD,
  the local caller gets the busy 503 some 300 ms after it asked, and the
  session goes on (`cloud_e2e_tests::the_relay_gives_up_after_its_wait`);
  with the same 300 ms and a stream holding the turn, a whole question and
  a stream asked behind it get the busy 503 some 300 ms after they were
  asked, not when the stream ends, and never reach the TD
  (`cloud_e2e_tests::a_caller_still_in_line_when_the_wait_runs_out_is_told_busy`);
  at T = 5 ms, with the sealed wait shortened to 500 ms, the other to 3 s
  and a stream holding the turn, a whole sealed request asked behind it
  gets the busy 503 some 500 ms after it was asked and never reaches the
  TD, while the same bytes sent once the TD's clock has moved a window on
  get the 400
  (`cloud_e2e_tests::a_sealed_request_still_in_line_at_its_wait_is_told_busy_never_stale`);
  at T = 5 ms, three whole questions asked 50 ms apart behind a held stream
  reach the TD's model in the order they were asked
  (`cloud_e2e_tests::callers_in_line_reach_the_td_in_the_order_they_came`).
  The four-process test no longer sends its sealed request again itself.
  Since 2026-11-25 the relay also looks at its caller, every 100 ms,
  while it opens and attests a connection to the TD for a send, and once
  more, with the clock, right before it hands the request over: a
  request whose caller is seen gone by then is not handed over, a
  connection still in its handshake or session quote is dropped, and the
  turn goes to the next request. Until then a caller who left during
  that attestation, as after a busy answer that closed the previous
  connection, still had its request sent once the new connection was
  ready, and a whole request then held the turn until the TD had
  answered it. A request already handed over is not cut by its caller
  leaving; the relay's call timeout of 15 minutes still ends it, and its
  caller, if still there, then gets a 502 and nothing is sent again. Tested in the lab at the production tick (T = 100 ms),
  the TD closing the connection after each busy answer and its session
  quotes coming 1.5 s late: a whole question, and a whole sealed request,
  whose caller closes its socket while the session quote of the next
  connection is awaited reaches the TD's chat routes once and no more,
  where it used to reach them a second time, and within 500 ms of that
  close the relay asks the session quote of a connection for the next
  caller, who is answered
  (`cloud_e2e_tests::a_caller_who_leaves_while_a_new_connection_is_attested_is_not_sent_again`,
  `cloud_e2e_tests::a_sealed_caller_who_leaves_while_a_new_connection_is_attested_is_not_sent_again`);
  over an in-memory pipe, a connection not ready whose caller leaves
  250 ms on gives up within 150 ms of that, one ready at once, its
  caller already gone, gives up on each of the relay's five sends, no
  byte reaching the TD's end of the pipe
  (`remote_verify::tests::nothing_is_handed_to_a_connection_once_the_caller_has_left`),
  and a question of 1 MiB whose caller leaves once the TD's end has read
  its first bytes still arrives whole
  (`remote_verify::tests::a_request_handed_over_goes_out_whole_when_its_caller_leaves`);
  with the clock paused, a send not handed over because its caller had
  left ends the request, no send after it and the turn free
  (`local_api::tests::streams::a_send_whose_caller_left_before_the_hand_over_frees_the_turn`).
- The relay sends a large busy request again less often, and waits out the
  TD's quote limits during a busy wait (2026-11-24). A request whose body
  is 64 KiB or less is still sent again 100 ms after each busy answer
  (`local_api::TD_BUSY_LARGE_BODY`); a larger one, which takes the user's
  uplink each time, 100 ms after the first busy answer, then twice the
  wait before after each further one, at most 1 s apart
  (`local_api::TD_BUSY_RETRY_AT_MOST`). A new connection that the TD's
  quote limits refuse once the TD has answered busy (429 "too many
  quotes", or their 503) is no longer passed on: the relay waits the
  refusal's `Retry-After`, 1 s when it names none
  (`local_api::TD_QUOTE_WAIT`), and sends again. The 120 s and 60 s waits
  do not change and hold these waits too; no send starts at or past them,
  and the caller then gets the TD's last busy 503. A quote refusal before
  any busy answer, and any other error, are handled as before. Tested in
  the lab at the production tick (T = 100 ms), the model held about 2 s by
  another caller of the TD and the lab TD closing the connection after each
  busy answer, once it has read the body: a whole sealed request in the
  1 MiB bucket is sent
  five times in the first 2 s, at about 0, 100, 300, 700 and 1500 ms, and
  served, where it used to be sent eleven times and get a 503 without the
  busy code after 1.16 s
  (`cloud_e2e_tests::a_large_request_to_a_td_that_closes_on_busy_is_sent_again_slower_and_served`);
  a question of 300 KiB whose next connection the TD refuses with a 429
  "too many quotes" is sent again 1 s after the refusal and answered, where
  its caller used to get the 503 that carries the 429
  (`cloud_e2e_tests::a_quote_refused_while_the_td_is_busy_is_waited_out`).
  Unit-tested: the waits of a 64 KiB request are 100 ms each and those of a
  1 MiB one 100, 200, 400, 800, 1000 and 1000 ms
  (`local_api::tests::streams::a_busy_request_waits_more_between_sends_the_larger_its_body`);
  with the clock paused, no send starts at or past the end of the wait
  (`local_api::tests::streams::a_busy_request_is_sent_again_at_its_pace_until_its_wait`),
  and a refusal's `Retry-After` of 2 s, or 1 s when it names none, is
  waited, one past the end of the wait not
  (`local_api::tests::streams::a_quote_refused_during_a_busy_wait_is_waited_out_within_the_wait`).
  The wait now counts from the request's head at the relay, the time its
  body takes to come in included: it counted from once the body was in,
  so a body that came slowly had the whole wait again after it. Nor is a
  request handed to a connection to the TD once the wait has run out: the
  relay looks at the clock last, right before it hands the request over,
  and a new connection whose handshake or session quote has not ended by
  then is dropped, the request not handed to it, and the caller gets the
  busy 503 at once, the TD's last one or, before any busy answer, the
  relay's own; the request used to leave once that connection was ready,
  past its wait. A request handed over in time has its first byte written
  as soon as the connection's task runs, and the end of the wait does not cut
  a request whose first byte is written (the relay's call timeout of 15
  minutes still does); a sealed request's 60 s wait so leaves 60 s
  of its 120 s replay window. Tested in the lab at the production tick,
  the TD closing the connection after each busy answer and its session
  quotes coming 1.5 s late: a question with a wait of 1 s is sent once,
  its next connection cut at the end of the wait, the question never
  reaching the TD again, and its caller gets the busy 503 within 250 ms
  of that end, where the question used to be sent a second time 1.65 s
  after it was asked
  (`cloud_e2e_tests::a_send_whose_connection_is_ready_only_after_its_wait_never_reaches_the_td`);
  at T = 5 ms, the sealed wait shortened to 500 ms, a whole sealed request
  whose body comes in two halves 800 ms apart gets the busy 503 once its
  body is in and never reaches the TD, where it used to be served
  (`cloud_e2e_tests::a_sealed_request_whose_body_comes_slower_than_its_wait_is_told_busy_never_sent`);
  with the clock paused, a send whose connection is not ready in time
  ends the wait, the relay's busy 503 on a first send and the TD's last
  busy 503 after one, no send after it
  (`local_api::tests::streams::a_send_too_late_to_be_handed_over_ends_the_wait`);
  over an in-memory pipe, a connection not ready by a deadline 200 ms on
  gives up at that deadline, and one ready at once, given a deadline
  already reached, gives up on each of the relay's five sends (whole and
  streamed chat; whole, referenced and chunked sealed chat), no byte
  reaching the TD's end of the pipe
  (`remote_verify::tests::nothing_is_handed_to_a_connection_once_the_deadline_has_passed`).
- The phrases of `x0ne-infer/tests/public_claims.rs` move to a data file,
  `x0ne-infer/tests/public_claims/rules.tsv` (2026-11-20): one line per
  phrase, the rule then the phrase, which the test reads at its start. A
  check outside this repository, the site's, can read the same list. The 17
  rules, their 165 phrases, the patterns and what the test catches do not
  change; a new test holds the file to the rules and phrase counts of the
  array it replaces, and the file's lines to the form the matching expects.
- docs/benchmarks.md and bench/results/README.md say, for the H100 rows
  before x0ne Core, what docs/hardware-runs.md said of the same runs: from
  2026-10-18 on, the relay pinned the TEST archive key, which signed each
  image reference, and on 2026-10-28 and 2026-10-31 the TEST transparency
  log too. No figure changes.
- The host sampler's softmax sums with one accumulator in index order on
  every build (2026-11-14), the sum of candle 0.11.0 on the default x86-64
  target. A build with the `avx2` target feature took candle's AVX2 sum
  instead, which rounds differently; no build of the repository sets it, so
  no draw served moves. candle 0.11.1 picks its sum when it runs, AVX2 on a
  CPU that has it, and the draws no longer follow candle: its tests compare
  every step to candle 0.11.1 with the sum candle takes on the host
  (`draws_are_candles`, `softmax_is_candles`), and new tests pin the draws
  and probabilities of fixed rows to the digests of the values candle 0.11.0
  gave (`draws_are_pinned`, `softmax_is_pinned`), each case one that
  `draws_are_candles` had held equal to candle 0.11.0. A seed signed in a
  receipt gives the tokens it gave before, whatever the CPU's vector units.
- `x0ne-engine cloud up` and `run` move to the next zone when the one
  picked has no spot H100 capacity (2026-11-19). Google answers the insert
  with `ZONE_RESOURCE_POOL_EXHAUSTED` or a stockout; the session ended there
  (exit 92) although another of `europe-west4-c`, `us-central1-a`,
  `us-east5-a` might have had a GPU. Now the VM is confirmed absent in the
  first zone, the preflight and the quote are read again without it, and the
  session is created in the next zone with quota, under the same name. It
  does not move when `--zone` (or gcloud's default zone) named the zone, nor
  when the new zone's maximum cost is above `--max-cost` or, without it,
  above the quote confirmed: the message then names that cost. A stop asked
  for during the failed creation ends the run (exit 130)
  ([docs/cloud.md](docs/cloud.md)).
- The collateral of a verdict is fetched together, not one GET after the
  other (2026-11-10). The relay's verdict asks Intel and Google eight
  things in three round trips: the QE identity alone, whose `Date` header
  dates everything else; then, once the quote is verified and bound to the
  channel, the tcbInfo, Intel's `early` tcbInfo and QE identity, the PCK
  CRL, the root CA CRL and Google's endorsement; then the firmware binary
  the verified endorsement names. The TD's own live check asks its six
  together, `sdk_collateral` seven then the binary, and a connection's GPU
  proof sends its NRAS call and its JWKS GET together. No check changed or
  moved: each answer is read where it was before (`abreast.rs`), so a
  refusal is the one a serial run gave, code and words. Intel now sees up
  to five GETs at once from the relay, on up to five HTTP/1.1 connections,
  and six from a TD. Against the tests' fakes behind a proxy that waits
  50 ms before each GET, the relay's verdict took 169 ms instead of 428; no
  real service was measured.
- A TD hashes the weights once before it attests, not twice (2026-11-10).
  The intake (`registry::pull_served`) maps each weight file and hashes the
  mapping once: that sha256 is compared to the catalog's and is the file's
  line of the served digest. After a download this runs in `staging/`, last
  before the rename into `models/`: nothing enters `models/` unverified, and
  a file that is not the catalog's is refused as before (96). A
  `config.json` refused for `auto_map` or its architecture is now refused
  before the weights are hashed. The digest in the quote is still one the
  TD computed on the bytes it mapped. `x0ne-engine pull`, `verify` and the
  fetch of sealed weights are unchanged.
- x0ne Core reads the token table of `json_schema` once per loaded model,
  not for each request (2026-11-10). The table of the vocabulary's bytes is
  read at a model's first request under a schema and kept
  (`stepped::TableCache`), before the request waits for the engine; it holds
  the vocabulary alone, and a schema and its automaton live as long as their
  request. A seeded property plays 200 random schemas through one kept
  table and through a table read for each request: the same tokens, or the
  same error. On Qwen3-0.6B's tokenizer a read takes about 90 ms. No answer
  changes.
- Documentation says no more than the code does (2026-11-10). The README's
  opening says the cloud path does not start from this tree and that its
  `cloud up` example is a recorded session of a test build; its highlights
  name what the API refuses (tool calls, 400; `content` as an array of
  parts, 422) and call the SDK a prototype, not yet run in a browser tab.
  `docs/api.md` says that x0ne Core refuses `x0ne.conversation` with a 400,
  that candle is the one backend that keeps a conversation, and that a
  request that names no budget has 256 tokens. `docs/cloud.md`: "Every way
  it ends deletes the VM" is "How a session ends, and what is left", since
  a killed `up` leaves the VM until `--max-run`. `docs/running.md` says
  `gcp-cvm.sh` does not serve with this version. On hardware this Engine on
  x0ne Core has served `qwen3:8b` only, and the catalog's five models are
  no longer called the models "a session can serve". FEATURES: "Several
  clients at once" is "Up to three requests at once", from one client.
  `doc_claims_follow_code.rs` holds three of these to the code.
- `make ci` (2026-11-10, 2026-11-11). A run whose steps all build nothing
  (`fmt`, `ci-sh`, `features`, `deny`, `gitleaks`) takes no build lock. A
  run named by `CI_VERDICT_NAME=<name>` writes `out/ci/<sha>.<name>.json`
  and `latest.<name>.json`, never the verdict of `make ci`; a name outside
  lowercase letters, digits and dashes is refused (exit 2). The test steps
  run each test binary through `ci/test-runner.sh`, which has libtest print
  the time of each test and prints the CPU time of the binary in the step's
  log. `CHANGELOG.md` merges as a union (`.gitattributes`).

### Fixed

- A state of the transparency log that the relay cannot use is refused
  with 109, the code of the state, where it was refused with 100, the code
  of a reference the log does not show (2026-12-09): a state, a lock or a
  directory on the way to them that cannot be opened, read or written
  (another user's file that this user cannot open, a `tlog/` it cannot
  write in, a disk error), and a state that is not a checkpoint the pinned
  log signed. A script that read 100 looked for a fault of the log;
  `check-reference` and the session now name the state, and `up` reports
  95 with the relay's reason, as before.
- A sealed stream's turn, and the queue place it holds, end on the
  stream's own clock (2026-11-27). They ended at the first power of two of
  ticks after the request, counted on the TD's clock from the request,
  while the chunks are counted from the first chunk, which leaves late
  when a request takes more than a tick to start: the two counts differed
  when the generation ended between them. A stream of 16 chunks then held
  the place to its 32nd tick, so the next request of a caller that had
  read the end got a busy 503, and the time the place came back told a
  host on which side of the window the generation ended. The turn is now
  kept as the generation's last event goes and ends as the stream's last
  chunk leaves, a count the turn projects as it is kept from what the
  stream holds: the chunks built, the text still queued, the end. For a
  reader that stops reading, or a stream built late at a chunk, while its
  generation ends within its cap, it ends when the stream's clock would
  send that last chunk, and a stream not read until past that time counts
  as many chunks as its turn; for a reader that leaves before the
  generation is over, when the clock would send the first power of two of
  chunks, 16 at least, past the chunks already built and at or after the
  chunk it builds once the generation is over. A refused stream holds the
  place as an answer of 16 chunks, to the same time after the stream's
  start. A stream whose last chunk leaves while its generation still runs
  (cut at its cap, or 90 s without a token) holds the place until the
  generation is over, then to the next power of two of its clock's
  chunks, or past the cap to the generation's end; a stream not read
  while its generation outlasts its cap gets its place back at the
  generation's end. When the text, not the model, sets the count, the
  model is held until the queued text has left.
- `x0ne-engine cloud down` run while an `up` ends no longer says that
  another process is preparing a session (2026-12-02). `up` writes its last
  state and removes its control socket, then leaves up to 2 s to the `down`
  it answers before it exits and gives the session lock back. A second
  `down` that came in that time, from another terminal or run twice, found
  the lock held with no control socket, took the `up` for one that had not
  created anything yet, and exited 91; the session ended as it should, and
  the first `down` exited 0. `down` now waits up to 4 s for a process that
  holds the lock without a control socket, then reads the state again: for
  an `up` that ended with its VM deleted it says there is no session to
  stop (exit 0). A process still there after 4 s without a control socket
  is said to be preparing a session, as before (exit 91), 4 s later than
  before (`x0ne-engine-cloud/tests/chaos.rs`,
  `a_down_that_meets_an_up_at_its_end_waits_and_says_the_session_is_over`;
  `x0ne-engine-cloud/tests/fake_gcp.rs`,
  `down_says_a_process_that_holds_the_lock_with_no_socket_is_preparing`).
- docs/cloud.md, `x0ne-infer/src/archive_key.rs` and
  `scripts/pin-archive-key.sh` say what the archive key is (an Ed25519
  primary and one Ed25519 signing subkey bound to it, generated offline)
  where they cited a document absent from this tree, and FEATURES cites
  docs/cloud.md and `tests/pin_archive_key.rs` in its place (2026-11-25).
  `tests/doc_claims_follow_code.rs` holds the public texts to it.
- `x0ne-engine-tlog cosign` and `add-cosignatures` refuse a witness key
  named as the log before they read their standard input (2026-11-27). They
  read it first, so on an input left open the command waited for a request
  or a line it would then refuse. The refusal and its exit code (1) are
  unchanged, and nothing was written either way.
- FEATURES, "Confidential serving on your own servers" (2026-11-25): the
  planned entry cites the README, which announces it, where it cited a
  document of x0ne OS. `tests/doc_claims_follow_code.rs` holds every
  planned entry to a text of this tree.
- docs/cloud.md, the first session (2026-11-25): the files to get, to keep
  next to the reference and to install for the default reference now
  include `x0ne-cvm-<V>.json.tlog-proof`, which the relay requires with the
  `.sig`; the recipe named the image, the reference and its signature only.
  `tests/doc_claims_follow_code.rs` holds the recipe to the two files the
  relay reads next to a reference.
- `x0ne-engine cloud up` no longer says "No question and no session key
  were sent to the VM" when the relay ends the session after the key
  release started (2026-11-26): a key the TD refuses, or a model load or
  warm-up that fails in the TD, which ends no process there and is read by
  the relay on `/v2/ready` (`state: failed`, the TD's code and line). `up`
  now prints the relay's code and reason, says that this came after the
  verdict and is not a refusal of the proof, and that no question was
  sent; its error no longer starts with "proof refused". An evidence file
  the refusal names is printed there as before it. The wait itself already
  ended there, with the relay's code.
- The serial console's status block is read for the model download too
  (2026-11-26). On an image that runs `x0ne-infer fetch` before x0ne-infer
  starts, the block carries a `fetch=` line, which `up` ignored: a download
  that failed and was started again showed nothing until the boot timeout.
  `up` now prints the download's state when it changes, running, done, or
  retrying with its restarts and what its last exit code means, and again
  each time the restarts have doubled; the wait goes on as before. A
  download systemd will not start again ends the wait, since x0ne-infer
  requires it: `up` prints the exit code and its meaning, or that systemd
  gave none, saves the console, deletes the VM and exits 97. `td_console` gains `Fetch`, `fetch_why`,
  `Watch::fetch` and `Read::Fetch`. The console stays unverified text that
  can only end a wait.
- `td_console::why` says what 96 and 72 stand for today (2026-11-26). 96
  read "the pull failed (network, the source)": it now names the catalog's
  refusal, a store that does not hold the model as pinned on a TD that
  downloads nothing itself, and sealed weights that cannot be served, with
  the failed pull for a TD that pulls the model itself. 72 read "the
  model's shards disagree, after the pull": it now names the index and
  shards as read from the store, which is what an exit with 72 proves. Its
  other source, a load or warm-up that fails after the key release, ends
  no process and comes through the relay. docs/cloud.md follows, and its
  list of final codes names 90 in place of 85 and 86, which x0ne-infer
  does not exit with.
- `install.sh` still refuses a release without `SHA256SUMS.sig`, and now
  says what to do: install a signed release (`sh install.sh`, or
  `--version X.Y.Z`), or build from source; and where to report privately
  a release that should be signed. It sent every case to the security
  page. `ci/tests/installer.sh` checks the new advice.
- FEATURES.md counted 16 forbidden promises and 14 invariants; the threat
  model and `public_claims/rules.tsv` hold 17 rules, and the threat model
  15 invariants.
- README, "Verify a release by hand" (2026-11-20): `gh attestation verify`
  exits 4 and asks for `gh auth login` on a machine with no GitHub login.
  The README now also gives the way without an account: the attestation
  fetched from GitHub's public API, then `gh attestation verify --bundle`,
  run as written for v0.2.0-beta.7 with gh 2.104.0 and no login (exit 0).
  The Install section says what `curl | sh` needs (curl, `ssh-keygen` from
  OpenSSH 8.1 or later) and how to uninstall after a pipe
  (`sh -s -- --uninstall`); the quick start's `apt-get` line takes `-y`; the
  `cloud` commands' need of `$XDG_RUNTIME_DIR` (exit 91 without it) is said
  in the README; the binary sizes say where they were measured; the test
  count is the one of `make ci`, with its date.
- docs/ci-local.md gains "Rebuild a release yourself" (2026-11-20): the
  recipe of `release.yml` at the tag, run outside GitHub, which gave the
  sha256 of the three binaries and the three SBOMs of v0.2.0-beta.7 on
  2026-11-19 and again on 2026-11-20. It replaces "not measured" for the
  release workflow's registry path with a count.
- SECURITY.md and `deny.toml` said `paste` (RUSTSEC-2024-0436, unmaintained)
  came only through candle's `gemm`, so into the tests alone (2026-11-14). It
  also comes through `tokenizers`, a normal dependency of `x0ne-infer`: every
  build runs it, the image and the .deb included. It is a proc-macro, run by
  the compiler and not linked into the binaries. Both now say so.
- FEATURES.md and docs/cloud.md no longer say that no release and no package
  are published (2026-11-17): v0.2.0-beta.7 carries the client binaries. In
  that tag, README.md and docs/cloud.md named what was missing: no VM image
  was published and no release key was pinned. `tests/doc_claims.rs` holds
  the documents to the release `install.sh` names. The CHANGELOG and the
  comments cite no document that is absent from this tree.
- The fallback price of us-east5 is the Cloud Billing catalog of 2026-11-18,
  4.70 USD/h, not the 3.16 of 2026-10-16 (2026-11-19). The embedded table
  prices the VM when the catalog cannot be read, and `--max-cost` is then
  compared to it: at 3.16 it let through a session Google bills about
  40 % more. Each row now carries its own date and source, printed in
  the quote; us-central1 and europe-west4 keep their rows of 2026-10-16
  ([docs/cloud.md](docs/cloud.md)).
- An answer stops when its caller leaves (2026-11-10). A whole answer was
  generated to its end after its caller hung up; on candle and x0ne Core it
  now stops at the next step (`server::Caller`, set when hyper drops the
  request). A stream whose caller hung up before its header still had its
  prompt read when its turn came, since the generation's reader until the
  200 was the request's own task: the stream's sink now asks the caller too,
  before the prompt is read and at every step. A turn still lasts its ten
  ticks, and nothing is signed after a cancellation, as before. Not changed:
  the relay's local endpoint does not close the TD's connection when the
  caller of a whole answer leaves it, so that answer is generated to its
  end.
- `json_schema` (2026-11-10): an answer cut by its budget between two
  tokens of one character ended with U+FFFD; it ends at the last whole
  character of the document as far as it was written
  (`Constraint::text`). A document closed on the last token of the budget
  was reported with `finish_reason` `length`; it is `stop`.
- `x0ne-engine cloud` under a failing Google Cloud (2026-11-10).
  `tests/chaos.rs` runs `up`, `down`, `sweep`, `image import` and
  `image delete` against the fake Google Cloud with one fault at each
  request in turn (an HTTP error, a reset, a lost, stalled, cut or
  unreadable answer, an operation that fails or never ends), every ending
  signal at every phase of `up`, a killed `up` followed by `down` or
  `sweep`, generated arguments, and two commands at once; after each case
  nothing the command was in charge of is left, or the exit code is 94 and
  standard error names it with the command that removes it. Fixed:
  - a delete, and the read that confirms it, are asked again on a transient
    failure (408, 429, 5xx, no answer), four times at most within the
    operation's deadline: the VM, the session's firewall rule, and
    everything `sweep`, `image delete` and `image import` delete. One 503
    no longer leaves them, and a 404 that is not Google's is no longer
    taken for a deletion with exit 0;
  - a panic in `up` after the creation started skipped the deletion; the VM
    and its rule are deleted first, and the exit code is still 101;
  - after three failed reads of the VM while serving, `up` stopped watching
    for a preemption until the end of the session; it keeps reading, less
    often while Google does not answer, and says when the watch is blind
    and when it is back;
  - one failed read of an operation failed what it was doing (an import, a
    creation), or reported a deletion as not confirmed; it is read again;
  - a transit bucket whose creation lost its answer stayed, and an import
    that failed after asking for the image could leave the image unsaid:
    its message says whether the image exists, with
    `gcloud compute images delete`;
  - the quote priced no GPU when `machineTypes.get` said 0 accelerators,
    while the VM asked for one: the maximum cost was below the VM's.

  Tested against the fake Google Cloud only.

- A projection written in bf16 adds the parts cuBLAS splits it into in f32
  (2026-12-04): x0ne Core's files of 2026-12-04 are copied (fingerprint
  `44ccdf6ebfc7`, `x0ne-core/PROVENANCE.md`). The copy set cuBLAS's
  default math mode, in which the library may add the parts of a product
  it splits along K in the output type: each partial sum was rounded to
  bf16 before the addition, which costs a bf16 step of the partial sum,
  not of the result. The handle now sets
  `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`. Local mode runs its
  GPU products through the same handle (`x0ne-core/quant/src/hybrid.rs`),
  so the mode applies there too; not measured there. Measured on an RTX
  5090 with the guest's cuBLAS, 13.4.0 as x0ne Core's tools print in the
  same guest (the test does not print it), on random weights at the shapes
  of the bf16 projections of Qwen3-0.6B, Qwen3-8B and Qwen3-30B-A3B, 2 to
  512 rows per product
  (`gemm_is_the_reference_on_prefill_chunks_of_served_shapes`,
  `x0ne-core/oracle/tests/gpu_kernels.rs`): before, 2.8 % to 9.0 % of the
  outputs of each of the 11 cases were further from an f64 dot product
  than the bound of the kernel tests, the worst at 5.0 to 14.3 times the
  bound; now none is, the worst at 0.49 of it. The products of one row, a
  decode step, were within the bound before and after on the shapes
  `gemv_is_the_reference_on_random_shapes` draws, which are not the served
  ones. Speed, measured with x0ne Core's own tools on the same card, 3
  interleaved passes, medians: the first token of Qwen3-8B comes later,
  39.3 to 41.0 ms at 512 tokens, 343.7 to 353.5 ms at 4096 and 759.2 to
  778.6 ms at 8192 (2.6 % to 4.3 %). At 16384 tokens `x0ne-core-itl` does
  not establish a change (1799.7 to 1817.9 ms, inside the spread of its
  passes), and `x0ne-core-bench` shows about 2 % at 16120 tokens (1.733,
  1.757 and 1.754 s before; 1.782, 1.973 and 1.796 s after). The first
  token of Qwen3-0.6B, that of Qwen3-30B-A3B cut to 20 layers, and the
  decode rate of the three do not move beyond the spread of the passes
  (decode: under 0.1 %). Not measured: an H100, another cuBLAS version,
  and the speed of `x0ne-infer` itself.

### Added

- The `x0ne` command (2026-12-03), one name for the programs of x0ne:
  `x0ne <command>` replaces itself with the `x0ne-engine` installed next to
  it, with the same command line (`x0ne list` is `x0ne-engine list`), and
  `x0ne run` and `x0ne code` with `x0ne-run` and `x0ne-code`. It takes each
  program from the real directory of its own file, never from `PATH`, and
  refuses one that is not an ELF program for this processor, that group or
  others can write, it or its directory, that belongs, it or its directory,
  to an account other than the user's and root's, or that is x0ne's own
  file, a hard link under the program's name. A copy of x0ne under a
  program's name never runs itself without end: it refuses every command
  it is given (126), and a copy named `x0ne-engine` gets only commands
  from `x0ne <command>`; a copy named `x0ne-run` or `x0ne-code` gets only
  the arguments after `run` or `code`, and answers them as x0ne does, with
  its usage when there is none (exit 2), its help, "unknown command", that
  refusal when the first is a command, or, for `--version`, its own
  version, then a line for each program next to it: the first line of its
  `--version`, or why there is none; none is run more than once. Run by
  `x0ne --version`, a copy prints its own line only, which x0ne reports as
  an unexpected version line. It runs the file it checked,
  through its descriptor, never by its path again; `x0ne --version` names
  x0ne, then each program or why it was not run. Of an unknown command, it
  prints only the name of a `--flag`, never its value nor any other
  argument. It ships in the release archive, the `.deb` and its checks, and
  `install.sh`, which now puts the four binaries in a directory of their
  own, `~/.local/lib/x0ne/bin` (`X0NE_ENGINE_BINARIES_DIR`): it refuses one
  of another account, and removes there the write permission of group and
  others and adds none. Under a binary's name there, it removes a link
  without following it, and refuses a directory or anything else that is
  not a regular file. It copies the binaries into a new directory it makes
  there, and makes the links of the commands in it under names of its own,
  then renames each onto its name, never into
  a directory: the binaries there, and the links `x0ne`, `x0ne-engine` and
  `x0ne-engine-proxy` in `~/.local/bin` (`X0NE_ENGINE_INSTALL_DIR`), whose
  mode it leaves as it is: x0ne then works when that directory is
  group-writable. It ends with
  `x0ne --version` run from the binaries' directory, never through a link,
  and fails without the version line of `x0ne-engine`. An earlier
  install's `x0ne-engine` and `x0ne-engine-proxy` there become links, its
  `x0ne-engine-cloud` is removed, and `--uninstall` takes back both layouts.
  A release without `x0ne`, 0.2.0-beta.7 and those before it, installs the
  other three binaries and two links, and removes an earlier install's
  `x0ne` and its link.

- `GET /v1/models` lists each model's limits beside OpenAI's fields
  (2026-12-09): `context_length`, the context the model was loaded with
  (the context of its `config.json`, or less where the load cut it: a GPU's
  memory, a blind batch's class), until now written only to the node's
  journal, and `max_completion_tokens`, the server's ceiling on one answer.
  Names: OpenRouter's `context_length` (vLLM's `max_model_len`), and the
  request field the ceiling bounds. On the TD served directly, on the relay (from
  the TD's `/v2/ready`, which says `max_completion_tokens` too) and in local
  mode (`docs/api.md`).
- `x0ne-engine-tlog consistency` (2026-12-09) writes
  `<out-dir>/consistency/<k>` for each size k below the size N of
  the log's checkpoint: the `add-checkpoint` body from k to N, which
  x0ne-sdk takes as `tlog_consistency` once the log has grown past the
  checkpoint a client kept. Before, no tool wrote it from the files the
  log serves, and a client that kept size 2 could not move to size 3. The
  bodies are computed from `checkpoint` and `tile/` alone, one at a time:
  every tile is held to the checkpoint's root, and every name of the
  output to the bodies already served, before the first body is written,
  and each body's proof is verified before it is written. Damaged tiles,
  a head that does not extend the one of the bodies already served, a
  symbolic link, a `.` or a `..` in the output's path, a name a body
  could not replace, or a proof past the 63 hashes an `add-checkpoint`
  body holds (past 2^62 entries) write nothing (exit 1); the bodies have
  mode 0644 whatever the umask. Its memory does not grow with the log or
  with the bodies already served.

- The relay takes `--tlog-proof <file>` (2026-12-09): the reference's
  transparency-log proof is read from that file instead of
  `<reference>.tlog-proof`, by the same reader (a regular file, never
  through a symbolic link) and against the same pins, and a refusal names
  the file read. Without it nothing changes. A gateway passes the proof its
  timer renews where it lies, instead of a copy next to the reference that
  nothing renews and that stops being accepted alone once its cosignatures
  are older than the maximum age. `x0ne-engine-tlog verify` and the
  `cloud_probe` example take the same option.
- `x0ne-engine-proxy check-reference [--reference FILE] [--tlog-proof FILE]
  [--offline]` (2026-12-09) runs a session's checks of its image reference,
  by the same function, with no session: the pins, the signature, the log
  proof against the last checkpoint verified here, the image. One line,
  paths and reasons escaped, `accepted expires_at=<unix> (<UTC>)` and 0, or
  `refused (<code>)` and the session's exit; `expires_at` is the last
  second the checkpoint admitted is accepted without a read of the log.
  `--offline` reads nothing of the log, and writes the state as a session
  does. The log check reports that date (`transparency::Logged::expires_at`).
- SECURITY: the relay's state of the transparency log never goes back
  (2026-12-09). The last checkpoint verified was read, compared and
  written with no lock, through one temporary `<state>.tmp` every process
  shared: two relays, or a relay and a probe, could leave a smaller
  checkpoint over a larger one, after which a fork past the smaller one
  was compared with it alone, or a torn note that refused the next
  sessions. The state is now read, compared and written under an exclusive
  lock (`flock`, `<state>.lock`, 0600, never through a link), written
  through a temporary file of each write's own (created exclusively, 0600,
  synced, renamed, the directory synced), and a smaller checkpoint is
  never written. The evidence of a fork never replaces an earlier one.
- SECURITY: the relay's state of the transparency log is its user's alone
  and never waited for unbounded (2026-12-09). Without `XDG_STATE_HOME` and
  `HOME` it was kept in a directory of the temp dir of one name for every
  user, and no state directory was checked: one writable by others, a link
  or another user's is now refused (exit 109) before anything is written in
  it, as is a relay with neither variable. Each directory on the way to it
  from `/`, as the path is given and once its links are followed, is
  checked as OpenSSH's StrictModes checks the path to a key (root's or the
  user's, writable by no one else unless root's and sticky), walked one
  directory at a time through no link, a link followed only if it is
  root's or the user's: another user could rename the state directory away,
  or point a link on the way to it elsewhere, between two sessions (109).
  A lock open to its group or to others, or a state they can write, is
  refused (109), never chmod-ed: a chmod does not take back a descriptor
  another user opened before. Each file is opened, written and renamed
  relative to the directory checked (`openat`). A check waited for the lock
  with no bound, and held it while it read the log over the network: it
  now reads the log unlocked, waits 30 s at most (exit 108, "tlog state
  busy"), and compares again from the log's tiles when another check moved
  the state meanwhile, three times at most (108). The proof's quorum is
  checked again last, once the state is written and synced, at the time the
  admission took since it began, before the reference was read: a proof
  that expired meanwhile is refused (100). The state read, `tlog/` and each
  directory above it to `/` are synced at each session before anything is
  decided on them. docs/cloud.md, "Upgrade", says what
  an existing setup may have to change.
- The relay's state of the transparency log, its directories and every
  directory on the way to it may be writable by their group when that
  group has one member, their owner, counted as Debian's OpenSSH counts a
  group's members (`debian/patches/user-group-modes.patch`), so the private
  group and umask 002 of Debian's and Ubuntu's defaults pass: without this,
  `x0ne-engine cloud up` was refused (95, the relay's 109) before it made
  anything on such a machine (measured on Debian 13, 2026-12-10, before this
  release). A group with another
  member, with none, or that the account databases do not give is refused
  (109), the member named, and so is group write through a POSIX access
  ACL that names a user or a group, whose mask the group bits then are;
  writable by others, and a lock open to its group, still are (2026-12-10).
- A cloud start writes its timeline in the TD's journal (2026-12-04): one
  line per stage, `x0ne-infer: start-up: <stage> +<seconds> s (<seconds> s
  since the process began, <seconds> s since boot)`, for `process`,
  `attestation`, `weight pull`, `hashing`, `listening`, `key`, `model load`,
  `warm-up` and `ready`, in that order. The first time is the time since
  the line before, the second is monotonic from the top of `main`, the
  third is `CLOCK_BOOTTIME`, which places the process in the machine's
  boot. A line holds a stage name of that closed list and those three
  numbers, or `boot clock unreadable` in place of the third when the
  kernel does not give that clock, and nothing else: no model, digest, address
  or key, nothing of a request. A stage has one line, and a line whose
  write fails is lost: the lines are written with `writeln!`, whose error
  is dropped, not `eprintln!`, which panics when the write fails, so the
  timeline adds no panic. A stderr that blocks still blocks the stage that
  writes to it. Before, a cold start was read on the client's clock only, as
  three sums (`bench/results/2026-11-04-h100-tdx-cc-core-e2e/up-steps.json`).
  To read these lines a measurement needs a test image that copies them
  out: the production image does not print its journal on the serial
  console (x0ne-OS, `boot-report`). Where a stage's
  time is not what its name says: when `x0ne-infer fetch` downloaded the
  model before this process, `weight pull` is about 0 and the download
  is in none of these lines; an installed copy
  that fails its check is downloaded again inside `hashing`; under sealed
  weights the hashing is in `weight pull` when the file comes from the
  config's source, and in `attestation` when it is given by
  `--sealed-weights`, which is read and checked before the evidence is
  collected. `registry::Progress::fetched` is the intake's word that every
  file is in the store, before it hashes the weights. Nothing is measured
  on an H100 by this change.

- A blind batch, off by default (2026-12-02): the cloud config takes a
  `batch` field (`slots`, `class`, `chunk`, `cadence`, `host_rows`,
  `host_window_ms`), all or none; a field out of its bounds fails the
  config's read, which names it. A config without it is the same bytes as
  before, so its hash in the quote is unchanged; x0ne-sdk reads the field
  too. `x0ne-infer` serves requests together in steps of that one shape
  (`core_batch`): an op for every slot at every step, steps going on with
  no slot live, a host slot whose token is late held rather than waited
  for, and a request whose prompt and `max_completion_tokens` pass the
  class answered 413 under its turn, before any step. The model declares
  requests batched across clients, so the conformance suite fails it, and
  a cloud config that names a batch exits 80: this build links no engine
  that steps one. With lanes, the turns (`padding::Turns`) let as many
  answers in at once as there are slots, each started on a tick edge, and
  the cloud TD's admission takes one answer per slot, still with no queue.
- A batch of several clients' requests, off by default, which no build
  serves yet (2026-12-02). The cloud config takes an optional `batch` field
  (`slots`, `class`, `chunk`, `cadence`, `host_rows`, `host_window_ms`),
  all or none; a field out of its bounds fails the config's read, which
  names it. A config without it is the same bytes as before, so its hash in
  the quote is unchanged. A cloud config that names a batch exits 80: this
  build links no engine that steps one. `x0ne-infer` holds the Engine's
  side of such an engine (`core_batch`): a thread that hands it an op for
  every slot at every step, steps on a fixed grid of the host window, holds
  a host slot whose token is late rather than waiting for it, and clears
  every slot when it stops. The code keeps that grid for the thread's own
  work. How late the operating system wakes the thread is not bounded by
  the code, and is yet to be measured. A request whose prompt and
  `max_completion_tokens` pass the class gets a 413 in its turn, before any
  step. This side is tested against a stand-in engine only; whether a real
  step's time and transfers follow nothing but its shape is not measured.
  The model declares requests batched across clients, so the conformance
  suite fails it. With lanes, the turns (`padding::Turns`) let as many
  answers in at once as there are slots, each begun on the tick edge after
  its request arrived, and the cloud TD's admission takes one answer per
  slot, still with no queue. `x0ne-sdk`'s public `CloudConfig` gained the
  `batch` field: code that builds one with a struct literal must add
  `batch: None`. The SDK reads a session config that sets it, and stops it
  at `session` until a caller can ask for a batch.
- A fleet seen from the client (2026-11-20): x0ne-sdk chooses one of
  several TDs behind an untrusted gateway and verifies each one itself.
  `x0ne_sdk::fleet::Directory` reads the gateway's directory,
  `x0ne-fleet/directory/v1`: TD ids, states and loads, hints that nothing
  authenticates. `Selector` draws a TD by load, has the caller verify it
  under a nonce of its own, seals only to a TD whose key passed, serves the
  caller's model and is live, and reads the gateway's 409, 404, 429 and 503
  `td_starting` (`classify`), each path to one TD being
  `/v2/fleet/td/<id>/<rest>`. A request sealed to a TD stays on it; it goes
  out again once at most, after a 429 or `td_starting`, to the same TD, or
  a 409, to one other verified TD, and a 404, any other failure once sent,
  or one of those three answering its second send ends it; its 2xx is
  judged on the session as it stood when it was sealed; it lasts 600 s and
  waits 8 times at most by default (`Limits`, kept from the request's
  start), and its deadline ends it with its send unreported
  (`Selector::deadline`, `Selector::abandon`). The gateway sees the model,
  the TD chosen, the sizes and the timing. A gateway that lies about
  states or loads steers clients, which costs availability. A hostile
  gateway can make a request run at most twice, each time sealed to a
  verified TD; besides billing, the host sees the timing of both runs.
  Tested against simulated TDs behind a simulated gateway
  (`docs/fleet-directory.md`).
- The model owner's own release (2026-11-20). `x0ne_sdk::model_key` checks
  a TD's recipient quote against the key document the owner verified
  (`verify_recipient`), judges the owner's release policy on what was
  verified, and wraps the model key to that TD (`release`), with the
  relay's wire and HPKE code compiled in (`model_key_wire.rs`, `hpke.rs`,
  now under Apache-2.0). `x0ne-engine-proxy --owner-key-from-client
  --key-policy <file>` holds the policy and no key, carries the owner's two
  requests (`/v2/model-key/recipient`, `/v2/model-key`) to the TD on its
  checked connection, from a fixed `--listen` port, and reports `serving`
  only once the TD has loaded the model; its local status says `releasing`
  until then. A session that expires before the release ends with
  `refused` 72 and the relay exits 72. The mode needs a TD image with this
  change: an older one answers the key document with 503 `not serving:
  state is attested`. Tested against the simulated TD only
  (`docs/model-key.md`, `docs/fleet-directory.md`).
- A signed usage record next to a sealed answer, and a caller reference in
  the receipt (2026-11-18). On `POST /v2/e2e/chat` the receipt is inside the
  sealed answer, so a carrier that holds no key could not bill on it. A
  carrier that sends `x0ne-usage-reference` (64 lowercase hex digits) with a
  whole sealed request gets `x0ne-usage-record` on the answer: 200 bytes,
  the token counts, the model's digest, the session key, the reference and
  the SHA-256 of the receipt's signed payload, signed by the session key
  under its own domain, `x0ne-infer/usage/v1`. The receipt signs the same
  reference as `reference_hex`; a request may also name one itself as
  `x0ne.reference`, on every chat route. A receipt without a reference has
  the signed bytes it had. `x0ne_sdk::usage` checks a record
  (`check`, `matches_answer`); the relay carries both headers. The carrier
  learns the two token counts of that answer, nothing of its text. No
  record for a sealed stream yet. Tests on simulated evidence only
  (`docs/sdk-e2e.md`, "The usage record").
- `x0ne-core/oracle`: a CPU reference of x0ne Core's kernels and forward
  pass, and tests of the copy against it (2026-11-10). The tests that need
  no GPU run in `make ci` (step `core`, also under AddressSanitizer); the
  GPU ones and a performance ratchet (`ci/core-perf.sh`) run in
  `make core-gpu`, which writes `out/core-gpu/<sha>.json` and marks a step
  it could not run on a GPU `skipped`, never passed (`ci/core-gpu-check.sh`
  is the gate). The ratchet's baseline, `ci/core-perf-baseline.json`, is a
  regression reference for later runs on the same card, not a published
  benchmark: it holds one run, Qwen3-0.6B on an RTX 5090. The GPU tests of
  `x0ne-core/oracle` ran on that card through a GPU microVM: 13 kernel tests
  and 11 engine tests pass. Not run: the Qwen3-8B suite and
  compute-sanitizer.
- `make core-gpu` on a machine whose GPU no container can have
  (2026-11-10). `CORE_GPU_RUNNER` names a launcher that runs one program on
  the card and hands back its output and exit code (for example one that
  starts a microVM the card is passed to; none ships in this repository):
  the steps `test`, `reference`, `sanitize` and `perf` then run the binaries
  the `build` step left, with `x0ne-infer/` and `x0ne-core/` read-only under
  `/src` and the models under `/data`. A launcher that refuses, or no card,
  marks the GPU steps `skipped` with its reason; a launcher exit of 199 (the
  card no longer answers) stops the run, red, its `stopped` field saying
  "card lost". `sanitize` is `skipped` in that mode unless
  `CORE_GPU_RUNNER_SANITIZER` gives a copy of the tool, a path that has not
  run on a card. The `test` step without Qwen3-8B or the prompts runs the
  tests that need Qwen3-0.6B alone and is `skipped`, "partial", naming what
  it left out, so the gate still refuses it. Tested against a fake launcher
  (`ci/tests/core-gpu.sh`) and run once on an RTX 5090 with Qwen3-0.6B.
- `make bench`, a benchmark suite replayed by one command on the local
  NVIDIA GPU (2026-11-10). Tier by tier: x0ne Core alone per prompt length
  up to the largest context the card holds (a new example, `core-bench`),
  the server of the unit tests on Core streamed and whole, 1 to 32 clients
  against it (time to first token and response p50/p95/p99, throughput,
  503 and `Retry-After`, fairness, FIFO inversions), a soak of 10 minutes or
  more, and llama.cpp on the same ids when a GGUF and a llama-server are
  given. The verdict, `out/bench/<sha>.json`, and its Markdown report say
  the machine, the driver, the runner and the repetitions of every number; a
  model absent or too large for the card is skipped with why, never green.
  Each GPU's figures are held to `ci/bench-baseline.json` with a tolerance
  per tier, empty until the first run on the card. Its GPU runs without
  confidential computing: no figure of it goes into `docs/benchmarks.md`,
  which describes the suite under "The suite". The tiers are tested without
  a card against a fake runner (`ci/tests/bench.sh`, in `make ci`); none has
  run on a GPU yet. Nothing served changes.
- `backend::ChatRefused` (2026-11-10): a backend that renders a chat
  template may refuse messages the template refuses (a conversation that
  starts with an assistant message, for one); the server answers that
  request 400 with the reason, as it does for the other refusals of a
  backend. Neither candle nor x0ne Core returns it.
- Tests of what the code did and no test held (2026-11-10):
  - on the attested channel, a peer that shows the right certificate and
    signs the TLS 1.3 handshake with another key is refused with
    `BadSignature`, by the relay and by the TD (`tls.rs`);
  - a request sealed to the TD's key for any route of the TD's router but
    `POST /v1/chat/completions`, or for another spelling of that route, gets
    the refusal of a request that does not open, and the model does not run
    (`e2e_td_tests.rs`, the routes read from the source);
  - a QE identity rewritten to name another quoting enclave is refused at
    its signature, on the quote and collateral that pass intact
    (`tcb_policy_live.rs`);
  - the padding of every build that serves is 100 ms ticks, ten at least:
    `padding::Tick` has no field and one value outside `cfg(test)`, and no
    flag, variable or configuration field reaches it
    (`tests/cloud_source_sweep.rs`); under `cfg(test)`, the unit tests that
    assert no time take a 5 ms tick;
  - seeded properties for schemas, streams and admission
    (`generation_prop_tests.rs`, `service_prop_tests.rs`), which found the
    `json_schema` and caller defects above, and seeded mutations of every
    parser of hostile bytes from the real fixtures (`fuzz/README.md`), which
    found the `Date` header, TDVF and Intel `signatureAlgorithm` defects
    above;
  - the TD's head-timeout test starts its clock before its TLS handshake,
    and the scenario of bodies past their cap reads the 413 through a client
    that keeps what came before a reset: both failed now and then under load
    with no defect of the server.
- Coverage-guided fuzzing (2026-11-14, extended 2026-12-01): twelve
  cargo-fuzz targets in `fuzz/`, a workspace of its own with its own lock
  file, which the root's builds and `make ci` do not see; `make ci` runs
  none of them. `chat_request` (a chat body, the chat templates, an
  accepted `json_schema`), `sealed_request` (what opens on
  `/v2/e2e/chat`, sealed under the gateway's public key), `prompt_tokens`
  (a message that types a control marker), `attestation` (the quote, the
  event log, an SEV-SNP report and the whole verdict of `verify_quote` with
  one piece replaced) and `answer_stream` (a streamed sealed answer as the
  SDK reads it); since 2026-12-01, `openpgp` (OpenPGP keys and the check of
  a file against them), `tlog` (the notes, checkpoints and proofs of a log,
  and the offline check of a logged file), `ohttp_key_config` (OHTTP key
  configurations and x0ne-ohttp's node sets), `bhttp` (Binary HTTP under
  the OHTTP layer), `sse` (the event streams the relay and the local client
  read), `relay_event` (the lines between the cloud CLI and its relay) and
  `documents` (the JSON documents the hostile-text suite reads, receipts
  among them). Each holds an oracle besides "no panic", such as the TD and
  the SDK reading the same decoding from one body.
  `.github/workflows/fuzz.yml` runs the first five 2 minutes on every pull
  request and push to `main`, 30 minutes every night; the seven later ones
  run by hand. `fuzz/README.md` says how to run one.

## 0.2.0-beta.7 — 2026-11-07

This version's number was set on 2026-10-18, by the entries at the end of
this section; the others landed until 2026-11-07.

### Added

- `install.sh` installs the client binaries of a GitHub release
  (2026-11-07), adapted from x0ne-Harness's installer: Linux x86_64 with
  glibc only, over https only, `~/.local/bin`, no sudo, no other request.
  It verifies `SHA256SUMS.sig`, the maintainer's SSH signature of
  `SHA256SUMS`, with `ssh-keygen -Y verify` (OpenSSH 8.1+) against the key
  written in the script, before it downloads the archive (2026-11-07); it
  refuses a missing or invalid signature, a missing or older `ssh-keygen`,
  and a signed list whose first line names another release. No variable or
  option changes the key or skips the check. Then it refuses a missing or
  mismatching checksum, and runs `gh attestation verify` when gh 2.56+ is
  logged in, refused on failure. It installs the release on its `VERSION`
  line (GitHub's `releases/latest` skips pre-releases), takes `--version`,
  and runs the new `x0ne-engine` before it replaces anything.
  `make install-check` tests it against fake releases signed with a test
  key, in Debian 13, Ubuntu 24.04, Fedora 43 and Alpine 3 containers
  (`ci/tests/installer.sh`, `ci/install-matrix.sh`), and so does the
  `ci-scripts` job; the same test checks the key of `install.sh` and of the
  README against its fingerprint, and replays the README's `.deb` steps,
  which download the `.deb` only once the signature and the list verify,
  and stop at the first failed check, before `dpkg`.
- The release workflow attaches `x0ne-engine_amd64.deb` and `install.sh`,
  both in `SHA256SUMS` and attested (2026-11-07); `SHA256SUMS` starts with
  `# x0ne-Engine <tag>`, and the maintainer signs it and uploads
  `SHA256SUMS.sig` to the draft before publishing it (`docs/BRANCHING.md`,
  2026-11-07). The maintainer signs only the downloaded file whose build
  provenance `gh attestation verify` (gh 2.102.0+) checked first: signed by
  `release.yml`, built from the tag's ref and commit on a GitHub-hosted
  runner; the draft's copy must then be the bytes signed.
  `ci/tests/installer.sh` replays these steps with a test key and a fake
  gh. The `.deb` ships the
  archive's three binaries (`ci/deb-pack.sh`: the fields of
  `ci/deb/x0ne-engine.ctl`, dpkg-deb, every date at `SOURCE_DATE_EPOCH`;
  `ci/deb-verify.sh` checks it); the two builds must give the same `.deb`.
  Before the draft, a new job installs the archive with `install.sh` in
  Debian 13, Ubuntu 24.04 and Fedora 43 (refused on Alpine 3), and the
  `.deb` with `dpkg` in Debian 13 and Ubuntu 24.04. The tag must equal
  `install.sh`'s `VERSION`.

### Security

- Receipt signatures are checked with `verify_strict` (2026-11-05). `verify`
  accepted a small-order key: with the identity point as the key, the
  signature (R = identity, s = 0) verified over every body, and
  `receipt::verify_signed` passed such a forged receipt. The relay and the
  client compare the receipt's key with the attested one next, and refused it
  already.
- An NRAS token without `eat_nonce` is refused by name, and so is an empty
  expected nonce (2026-11-05). An absent claim read as an empty nonce and
  matched an empty expected one. Every caller in this tree passes 64 hex
  digits.
- A TDX quote whose QE report carries non-zero bytes in
  `report_data[32..64]` is refused (2026-11-05). No check read them; Intel's
  TD QE writes zeros there. Producing such a report takes the PCK key or a QE
  other than Intel's: no attack is known.
- A QE identity whose schema version is not 2 is refused by name
  (2026-11-05), as a tcbInfo of any version but 3 already was. Such a
  document needs Intel's signature: this refuses an unknown value, not a
  forgery.
- An NRAS token whose JWS header lists `crit` is refused (RFC 7515, 4.1.11;
  2026-11-05): this verifier understands no extension and read past it. The
  header is under NVIDIA's signature.
- A catalog pull and the TD's fetch of a sealed source refuse a redirect from a
  public endpoint to a literal loopback, link-local, private or unspecified
  address or a metadata name, before any connection, and say so (2026-11-05).
  Until then only the scheme was checked: a 302 to `https://0.0.0.0:<port>/`
  reached a service on the machine's own loopback. Names are not resolved, as
  for the source itself.
- The TD closes a connection whose next request head is not whole within 61
  minutes of the handshake or of the previous answer's end, slow or idle, and
  counts it (`head_timeouts`, 2026-11-05). There was no limit: hyper drops its
  30 s default when no timer is set. An idle relay connection is closed too;
  the relay opens a new checked one.
- The relay compares the bearer token of its local endpoint with `subtle`
  (2026-11-05). The hand-written comparison compiled without a branch on the
  data (rustc 1.98.1, opt-level 3), but nothing guaranteed it.
- x0ne-sdk for wasm32 with `test-anchor` is refused by its build script
  unless `X0NE_SDK_BENCH=1` (2026-11-04). Such a `.wasm` takes the roots a
  policy names (Intel's, Google's, NVIDIA's), the TEST archive key and the
  TEST log, and nothing stopped a page from loading one.
  `scripts/sdk-wasm.sh` and `scripts/e2e-local.sh` set it and keep the
  bench's `.wasm` under `out/`; no wasm module is in the sources
  (`x0ne-sdk/tests/test_anchor_guard.rs`). Native builds are unchanged:
  x0ne-infer's tests and examples, release ones included, link x0ne-sdk
  with the feature.
- `x0ne-engine-proxy` exits 73 when it cannot make itself non-dumpable, and
  drops its core limit (`harden::process`, as `x0ne-infer` does;
  2026-11-04). It ignored what `prctl` returned until then.
- `x0ne-infer seal` refuses a file over 2^36 - 32 bytes, AES-GCM's limit
  for one message, before reading it, and `seal::seal` returns an error past
  that limit (2026-11-04). It panicked there, under the 128 GiB weights cap.
- `x0ne-infer` built without debug assertions also exits 73 first thing in
  `main` when `LD_LIBRARY_PATH`, `CUDA_INJECTION64_PATH` or
  `NVTX_INJECTION64_PATH` is in its environment, whatever the value, naming
  it (2026-11-04). x0ne Core and NVML open `libcuda.so.1`,
  `libcublas.so.13` and `libnvidia-ml.so.1` by name after `main`: a
  `libnvidia-ml.so.1` put on `LD_LIBRARY_PATH` ran its constructor in a
  release build before this change. The CUDA driver loads the library
  `CUDA_INJECTION64_PATH` names, NVTX the one `NVTX_INJECTION64_PATH` names,
  and cuBLAS and cuBLASLt carry NVTX. A debug build takes the three: cargo
  sets `LD_LIBRARY_PATH` for every test. The Containerfile no longer sets
  `LD_LIBRARY_PATH`: its image finds cuBLAS through
  `/etc/ld.so.conf.d/x0ne-infer.conf` and the loader's cache.
- In local mode `--expected-model-digest` is compared on the plaintext
  weights read, before a backend is opened or parses them (exit 77,
  2026-11-04); x0ne Core loaded them first until then. Sealed weights are
  pinned on the model loaded, as before.
- `--device cuda:N` with N other than 0 exits 81 when the flags are read
  (2026-11-04): x0ne Core runs on GPU 0 only, and refused it with 79 after
  the attestation. The help says `--device <cuda|cuda:0>`.
- `ci/release-refusal.sh` runs 22 cases on each binary instead of one
  (2026-11-04), all decided before any evidence: no argument (87), the CPU
  asked to serve in six forms (90), each variable `harden.rs` refuses (73),
  `--device cuda:1` and `cpu:0` (81), `--attest gpu` and `CPU` (82), the
  lab server's flags (2), a session key or a pin in cloud mode (95).

### Removed

- `bench/h100/` (2026-11-04): the scripts of an H100 bench campaign, not
  executed (its README said so).
- The lab server (2026-11-04): `x0ne-infer-lab` with its
  `not-confidential`, `learn` and `decide` features, the `/learn` routes and
  the lab's `/v1/decide`, `x0ne-engine run`, `x0ne-infer-ssh-chat`, the
  per-request LoRA adapters, the lab's container image and its package.
  `x0ne-engine run` is refused by name and points to `x0ne-engine cloud run`.
- The `x0ne-infer` package (2026-11-04): the TD's server ships in the CVM
  image only, built with x0ne Core (`cuda nvml`); the `.deb` keeps the
  client, `x0ne-engine`, `x0ne-engine-cloud` and `x0ne-engine-proxy`.
  The release archive, `x0ne-engine-<target>`, carries the same three
  binaries, and the release workflow builds no image of the server.
- The CPU-only mode (2026-11-04): `--attest cpu`, a TDX guest without a GPU.
  It ran on the engine before x0ne Core; x0ne Core runs on the GPU only, and
  `--attest cpu` is refused, by the server (exit 90), by
  `x0ne-engine-proxy` and by x0ne-sdk (`attest=cpu`).
- Verified decisions (2026-11-04): `x0ne-infer --decide` (feature
  `confidential-decide`), its GLiClass encoder over ModernBERT, the decision
  receipt and `x0ne-decide-verify`. They ran on the candle library.
- Conversations kept between turns, from the served build (2026-11-04):
  x0ne Core keeps none, so a request with `x0ne.conversation` gets a 400
  naming it, on every model, and each turn is computed from token 0. The
  code stays with the engine before x0ne Core, which only the tests build
  (`docs/session-kv-cache.md`).
- Models other than Qwen3 (2026-11-04): `olmo2:1b`, `ministral3:8b` and
  `ministral3:14b` leave the catalog, which keeps `qwen3:0.6b`,
  `qwen3:1.7b`, `qwen3:8b`, `qwen3:14b` and `qwen3:32b`: x0ne Core runs
  Qwen3 dense in BF16 only. Their figures in `docs/benchmarks.md` and
  `docs/hardware-runs.md` stay as dated measurements of the engine before
  x0ne Core.

The entries below that name them, or that say a model runs on candle, are
history: candle has been the CPU reference of the tests since 2026-11-04.

### Changes, newest first

- The draft release's notes are a link to the tag's `CHANGELOG.md` when the
  version's section is over 125,000 bytes (2026-11-07). GitHub refuses a
  longer release body, and the release job then failed after the
  attestation, with no draft: this section was 125,589 characters on
  2026-11-07. `ci/tests/release-notes.sh` replays the step with a fake `gh`
  (in `ci-sh`): this CHANGELOG, a short section, one over the cap, none.
- A `memfd_secret` key is tested against `process_vm_readv(2)` as well as
  `/proc/self/mem` (2026-11-07): the read fails with EFAULT, while a heap
  buffer, the control, reads back. Measured on 6.12.115; with the key on an
  ordinary memfd named `secretmem`, the read returned the key's bytes and the
  test failed. The `mlock` fallback still has to carry `lo`, `dd` and `wf`.
- The `memfd_secret` tests no longer pass on the `mlock` fallback where the
  kernel offers `memfd_secret` (2026-11-06). They ask the kernel for a
  descriptor themselves: where it gives one, a key in `mlock` memory fails,
  as does a mapping other than `/secretmem (deleted)` (an ordinary memfd
  named `secretmem` maps as `/memfd:secretmem (deleted)`), and the
  `/proc/self/mem` test no longer returns early. A `SecretBytes` that never
  called `memfd_secret` passed both before. The `Unevictable` measure reads
  the test's cgroup v2 `memory.stat` where it has one, else `/proc/meminfo`,
  and holds a lock file in the temporary directory: copies started 1 s
  apart counted each other's pages, in two containers through
  `/proc/meminfo` and in one, as `make ci`'s three test profiles share it.
- `SecretBytes` writes its `memfd_secret` pages when it is made, by
  `read(2)` from `/dev/zero` (2026-11-06). A kernel with Linux commit
  97d34aa65c29 counts them against the user's `RLIMIT_MEMLOCK` at that first
  write: past it, the kernel's copy fails with EFAULT, where a store from the
  process got SIGBUS. Construction then falls back to `mlock`, and fails if
  that fails too, naming both and the limit: with `RLIMIT_MEMLOCK` 0, cloud
  mode exits 97 at its TLS identity, where it died of SIGBUS on 6.12.115
  (`tests/process_hardening.rs`). `MADV_POPULATE_WRITE` does not fault these
  pages in (EINVAL, measured on 2026-11-05).
- The relay makes each GET to Intel (PCS, root CA CRL) up to three times:
  again 1 s then 2 s after a transport error, a 5xx or a 429, never after
  another answer or a document that does not parse (2026-11-06). Each
  GET has 20 s, so one document takes 63 s at most. Three failures refuse
  with 76 as one did, and the reason now carries the transport error's
  causes, where reqwest's summary said "error sending request" alone. On
  2026-11-06 one transport error on the root CA CRL refused a paid H100 VM
  with 76; the server answered two minutes later. Google's bucket is still
  read once.
- `x0ne-engine cloud up` and `run` exit 102 when the model owner's key
  policy refuses the TD or the session, as the relay does (2026-11-06). They
  kept the relay's codes 64-87 only: on 2026-11-06, on an H100 TDX VM the
  policy did not name, `up` printed `REFUSED (102)`, sent nothing to the VM,
  deleted it and exited 95. Any other relay code is still 95. The help and
  docs/cloud.md list 102.
- The `memfd_secret` test checks that the pages stay out of swap, not that
  they are `mlock`ed (2026-11-05). Linux commit 97d34aa65c29 (stable
  6.12.113, CVE-2026-93243) no longer marks a `memfd_secret` mapping
  `VM_LOCKED`; its pages stay unevictable. The test writes up to 4 MiB of
  `memfd_secret` memory and as much ordinary memory, and requires
  `Unevictable` in `/proc/meminfo` to grow by three quarters of the first
  at least and by less than a quarter of the second. It passes on 6.12.111
  and 6.12.115, and fails when the region is an ordinary memfd. The same
  commit counts these pages against the user's `RLIMIT_MEMLOCK` when they are
  first written: past it, `SecretBytes` got SIGBUS at the first write,
  where its construction failed with an error before (the TD exited 97);
  since 2026-11-06 construction fails there again (above).
  The docs no longer call this memory locked.
- x0ne Core is the served engine (2026-11-04). With the `cuda` feature, the
  attested server runs the model on x0ne Core, written for this project in
  Rust and CUDA: its kernels compiled ahead of time, one arena reserved at
  load, one CUDA graph replayed per generated token (`x0ne-core/`, copied
  from x0ne Core as `x0ne-core/PROVENANCE.md` says;
  `x0ne-infer/src/core_backend.rs`). It replaces the engine built on the
  candle library (Hugging Face, 0.11.0), which stays in the tests only, as
  the reference x0ne Core is checked against:
  `cargo tree -e normal -p x0ne-infer --features "cuda nvml"` lists no
  `candle-*` crate (277 packages, none of them candle, measured on
  2026-11-04). A seed signed in a receipt draws the tokens it drew before
  (`x0ne-infer/src/sampler.rs`, tested against that reference). The context
  is the model's whole `max_position_embeddings`, reserved in the arena at
  load: a model whose arena does not fit the GPU is not loaded, where the
  engine before x0ne Core cut the context to the memory left
  (`x0ne-infer/src/core_backend.rs`, read in the code). The receipt's format
  does not change: it names no engine; the image's measurements name the
  binary, and x0ne Core with it (x0ne-cvm 0.2.9, built on 2026-11-04: its
  `x0ne-infer`, SHA-256 `0254fd6b…`, in the dm-verity tree whose root hash
  `c708283b…` is on the kernel command line; RTMR1 `59a3b771…` and RTMR2
  `7c34a34b…` as its build predicts them). That image is not published. It
  was built from x0ne OS sources that are not published either, and from a
  pre-release commit of this Engine whose `x0ne-infer` predates the Security
  entries above and the x0ne Core copy's current fingerprint; its
  `x0ne-infer --version` names that commit, so a build of this tree does not
  give these fingerprints. On
  2026-11-04 `x0ne-engine cloud up` refused the run's relay, a test build,
  before the token (exit 95, no VM created). Later that day, with the `up`
  of an earlier build (sources of 2026-10-31), the image booted in a TD on
  an H100 in CC mode: verdict VERIFIED under the transparent TCB policy,
  RTMR1 and RTMR2 as predicted; the SDK sealed one question and verified the
  answer's receipt (`docs/hardware-runs.md`, the run of 2026-11-04 on x0ne
  Core); 36 answers streamed through the relay, every receipt
  verified by it (`bench/results/2026-11-04-h100-tdx-cc-core-e2e/`). A TEST
  measurement, with the TEST archive key and the TEST transparency log, not
  a release measurement: a release relay waits for the signing ceremony. x0ne
  Core alone, its own bench on a bench image without NVIDIA attestation,
  decoded `qwen3:8b` on an H100 at 138.62 tokens a second after a 20-token
  prompt in a TDX VM in CC mode (2026-11-03; `docs/benchmarks.md`,
  `docs/hardware-runs.md`, `bench/results/2026-11-03-h100-tdx-cc-core/`);
  on 2026-11-04, its per-token bench in CC mode decoded `qwen3:0.6b`,
  `qwen3:8b`, `qwen3:14b` and `qwen3:32b`, from 729.62 to 35.15 tokens a
  second (`bench/results/2026-11-04-h100-tdx-cc-core-bench/`).
- Corrected (2026-11-04): the padding of an answer's length (2026-10-24,
  below) hides it from the network, not from the VM's host. The computation
  stops when the generation ends, and x0ne Core copies one token from the
  GPU and, after the first, replays one CUDA graph per generated token (read
  in the code): the VM's CPU time and the GPU's work follow the length. A
  host that reads them would count the tokens: deduced, not measured in CC
  mode (THREAT_MODEL.md, row "Host reading an answer's length from the
  computation").
- THREAT_MODEL (2026-11-04): a known attack, the choice of experts in a
  mixture-of-experts model read from the TD's memory accesses (Nuriyev and
  Kulp; SparSEEty; TDXRay). Not exposed by this version: no model of the
  catalog is a mixture of experts.

- Tests (2026-11-03): the two tests that read the TLS records a simulated
  TD writes for a stream failed on a loaded host (one CPU shared with 24
  busy loops: the one-size test in 10 runs of 20, the two-answers test in
  1 of 20). When the TD's task is not run for a tick or more, a frame
  already built leaves whole with the next one, in one record of two
  frames (1055 bytes for 512-byte frames), or with the last frame; the
  number of frames does not change. The tests now split those two records
  only, and any other size still fails them. The one-size test also checks
  that the frames, the last included, count to a Padme size, and a test of
  the stream's clock that a stall never writes more than two frames at once.

- Corrected (2026-11-03): the decode rates of `ministral3:14b` on the H100,
  runs of 2026-10-28 and 2026-10-31, are withdrawn from `docs/benchmarks.md`,
  `docs/hardware-runs.md` and FEATURES, with the ms per token and the fit of
  the second run. They were (N - 1) / (t(N) - t(1)) on whole answers whose
  time the TD pads to a Padme number of 100 ms ticks, ten at least (the
  SECURITY entry on an answer's length, below): in those two runs no whole
  answer took less than 1.197 s, and every t(N) - t(1) of the medians is a
  multiple of 100 ms within 0.012 s, a ratio of padded sizes rather than a
  decode rate. `docs/benchmarks.md` says so under Method, and `summarize.py`
  derives no decode rate from those two directories. The rates of `qwen3:8b`
  and `qwen3:32b` (2026-10-17, 2026-10-18, 2026-10-22) were measured without
  the padding and stand.

- Before publication (2026-11-03):
  `x0ne-engine-proxy pins` says `"test": true` for the TEST archive key and
  log of a debug build, and `cloud up` refuses that relay before the token
  (95), except against a test build's loopback fake. `cloud up` and the relay
  say that no question and no session key have been sent before the verdict;
  they said nothing had been, while the VM's metadata already held the session
  config and, with `--nras-key-file`, the NRAS key. The lock leaves the yanked
  crypto-bigint 0.7.6 for 0.7.10, and RUSTSEC-2026-0429 (zip) is ignored with
  the other zip extract advisories ([SECURITY.md](SECURITY.md)). FEATURES now
  gives the TCB policy's transparent default, the sampling a receipt signs and
  1,370 tests (`cargo test -p x0ne-infer`, 32 ignored); the README the device
  a receipt names (`cuda:N` or `cpu`), the binaries' sizes and the disk a
  first build takes. The CI's `test`, `msrv` and `stable` jobs build with line
  tables only, after freeing the runner's disk.

- The relay rebuilds a whole answer from what it verified (2026-11-02), as
  it rebuilds a stream: one choice, its text under the receipt; the receipt,
  its opening and the next turn's handle from their types; `usage` from the
  receipt's token counts. Two choices or none, a `usage` that differs from the
  receipt's, or an `id`, `created`, `model`, role or `finish_reason` out of
  shape is refused as a receipt that does not verify: a 502
  `receipt_verification_failed`, and the session stops (65). The TD's JSON
  went out as written, marked `receipt_verified`: a field added inside the
  receipt, outside the signed bytes, a second choice and the TD's own `usage`
  reached the client with it. The emulated stream (`stream_emulated`) is
  written from the rebuilt answer.
- The README and `docs/assets/how-it-works.svg` say what goes to the VM before
  the verdict (2026-11-02): the relay asks it for its proof, and sends no
  question and no session key. They said nothing was sent.
- The server is under AGPL-3.0-only (2026-11-02): `x0ne-infer`,
  `x0ne-engine-cloud`, and `x0ne-infer-core` with x0ne Core's two crates. The
  end of `LICENSE` adds a permission (AGPL section 7) to combine them with
  NVIDIA's CUDA and driver libraries. `x0ne-sdk`, `x0ne-confidential` and
  `x0ne-ohttp` stay under Apache-2.0, each with its own `LICENSE`, and so do
  the 18 files of x0ne-infer that `x0ne-sdk` compiles (an SPDX line opens
  each). `LICENSING.md` maps them; `x0ne-infer/tests/licensing.rs` holds it
  to the manifests and the license files. External pull requests wait for
  the Contributor License Agreement (`CONTRIBUTING.md`).
  `THIRD_PARTY_LICENSES.html` no longer lists x0ne's own crates and follows
  the current `Cargo.lock`.
- The C ABI keeps each thread's result apart (2026-11-02): `x0ne_result_ptr`
  points at the calling thread's last result, valid until that thread's
  next `x0ne_call`. One result was kept for the instance: two threads of a
  native host calling in turn could read each other's answer, or a buffer
  the other's call had freed. The handles stay the instance's, shared by
  its threads (`x0ne-sdk/tests/abi_ffi.rs`).
- No panic crosses the C ABI (2026-11-02): every export catches it;
  `x0ne_call` returns `{"ok":false,"code":101,"step":"panic"}` and drops
  every key, pending request and stream of the instance, whose state the
  panic may have left half changed (handle numbers are not reused). A panic
  aborted the native host before. In wasm32 a panic is still a trap:
  `js/x0ne-sdk.mjs` refuses every call after one. `OP_TEST_PANIC`, under
  `test-anchor` only, injects one for the tests.
- The C ABI sets apart what a receipt does not sign (2026-11-02; breaks
  callers of ops 3 and 8): they return `status`, `text` and `receipt` (op 8
  also `final_deltas`, `chunks`, `conversation`) and, under `unverified`,
  the answer's `body` (op 3) or the stream's `finish_reason` and `usage`
  (op 8), which sat beside the signed text. An answer with no checked
  receipt (the TD's refusal, a stream ended by an error event) is now an
  error, its status and body or error under `unverified`; op 8 returned it
  as a result, with `receipt.checked: false` beside unsigned
  `final_deltas`, and `chatStream` did not throw. `chat`, `chatStream` and
  `smoke.mjs` follow.
- The relay's key file: a fallback held to the caller's own directories,
  and the documentation of it (2026-11-02). Under `$XDG_RUNTIME_DIR`, else
  `/run/user/<uid>`, else `<temp dir>/x0ne-engine-<uid>` (macOS has no
  `XDG_RUNTIME_DIR`); each directory is created 0700, or must be a
  directory of the caller's uid, not a symbolic link, that no other account
  can write (the key's own: 0700); otherwise the relay stops with 98 before
  writing the key. The `/tmp` fallback had its mode corrected, its owner
  unchecked, and a symbolic link in its place was followed;
  `docs/attested-channel.md` named `$XDG_RUNTIME_DIR` alone. A relative
  `$XDG_RUNTIME_DIR` is ignored, as the XDG spec asks.

- The README rewritten for the publication (2026-11-01): a header with the
  tagline, badges and links, the 2026-10-18 run's output as the client printed
  it (project id and VM address withheld, lines over 100 characters cut),
  "Highlights", "How it works" with `docs/assets/how-it-works.svg`, "Status"
  (the sections "What is protected, and measured", "What is left" and "What no
  TEE protects", unchanged), "The crates", "Contributing" and "Security". The
  opening paragraph that counted the crates is gone: `doc_claims_follow_code`
  now holds the table "The crates" to `Cargo.toml` (every member, no
  stranger, the excluded `x0ne-infer-core` said to be a workspace of its own);
  the Status box's one new negation of the confidentiality claim is listed in
  `x0ne-infer/tests/public_claims/allowed.tsv`.
- Before the publication (2026-11-01): `CODE_OF_CONDUCT.md` names
  contact@x0ne.co for reports; `.github/dependabot.yml` gains a `docker`
  entry for the base images pinned by digest (Dependabot reads literal
  `FROM` lines; an image named by an `ARG` or in a workflow stays pinned by
  hand); `x0ne_sdk::LIMITATIONS`, `GPU_LIMITATIONS`, their copy in
  `docs/sdk-e2e.md` and `docs/cloud.md` date the TD's e2e routes and the GPU
  path to 2026-11-01 as well, where `docs/cloud.md` still said "run once".
- The documents after the H100 run of 2026-11-01, the first sealed stream on
  hardware: `docs/hardware-runs.md` records it (the relay's
  `sealed_streams` carried 1 and cut none); `docs/sdk-e2e.md`,
  `docs/limitations.md`, `docs/README.md` and the README no longer say that
  no sealed stream has crossed the relay on hardware; `FEATURES.toml` moves
  the sealed stream to the hardware level, dated 2026-11-01, and its planned
  entry keeps the browser tab.
- The NRAS signing chain's revocation is judged (2026-10-31): the relay,
  the TD's own gate and the SDK read the OCSP responses a document staples
  about the JWKS `x5c` (`nras_ocsp.rs`, RFC 6960: `successful`,
  `id-pkix-ocsp-basic`, one `SingleResponse` whose `CertID` names the
  certificate under its issuer, signed by the issuer or by a responder it
  issued and marked `id-kp-OCSPSigning`, `thisUpdate` not after now,
  `nextUpdate` present and not before now as RFC 5019 asks, issued at most
  a day ago as Intel's collateral, the nonce echoed when one was sent, no
  critical extension unread), under a policy every verdict names
  (`NrasOcspPolicy`): `required`, the default of a policy written without
  one, refuses anything short of a verified, current `good`; `transparent`,
  what production verifies with until the TD staples responses, refuses a
  verified `revoked` and names the rest, by certificate. Revoked:
  `NrasRejected::SigningChainRevoked`, 75; in the SDK the step is
  `revocation` (`Policy::nras_ocsp`, `with_required_nras_ocsp`, `nras_ocsp`
  in the ABI's policy, `nras_revocation` in its result). The document's
  `nras.ocsp_b64` and the key document's `nras_ocsp` carry the responses.
  The intermediate's own status is said unverifiable: NVIDIA publishes no
  CA 001. Tested on an in-process responder: good, revoked, unknown, stale,
  future, open-ended, forged, wrong serial, delegated responder with and
  without the mark, nonce, critical extension, responder error, under both
  policies. No TD fetches a response yet, and the verdict says so. Until
  then the chain's revocation was not checked at all.
- The SDK remembers the transparency log (2026-10-31): `attest::LogMemory`,
  the signed note of the last checkpoint it verified, returned with every
  admission for the caller to keep and handed back before the next
  (`admit_reference` takes it; `tlog_checkpoint` in and out of the ABI's op
  1, kept in `localStorage` by `js/x0ne-sdk.mjs`). The reference's
  checkpoint is held to it as a witness holds a submission (C2SP
  tlog-witness, `transparency::remember`): the same size must show the same
  root (`log-fork`), a smaller one is refused (`log-rollback`), a larger
  one is admitted only with a consistency proof from the remembered size,
  the tlog-witness `add-checkpoint` body (`tlog::parse_add_checkpoint`,
  `tlog_consistency` in the ABI; missing, truncated, altered, from another
  size, to another checkpoint or from another history: `log-consistency`),
  and a memory that is not a checkpoint of the pinned log refuses every
  reference (`log-memory`); each with the relay's log code, 100, the step
  named (`Refusal::step`, `step` in the ABI's result). Until then the SDK
  checked the proof it was given and kept nothing between calls. The SDK
  still fetches no checkpoint and no tile: the integrator supplies the body
  (`x0ne-engine-tlog witness-request`, or from the tiles). Tested on the TEST
  log grown in memory (`transparency::test_log::MemoryLog`), natively and
  through the C ABI; the `x0ne-engine-tlog cosign` command parses the body
  with the same function.
- `x0ne-engine cloud status --limits` shows each limitation the relay
  reported whole, up to 2000 characters, control characters still replaced
  (2026-10-31): the relay's `verdict verifier` line of that day's H100 run,
  1513 characters, was cut at 500 after its first clauses.
- The documents after the H100 run of 2026-10-31. `x0ne_sdk::LIMITATIONS`
  and `GPU_LIMITATIONS` (and their copy in `docs/sdk-e2e.md`) date the TD's
  e2e routes and the GPU path to 2026-10-28, 2026-10-30 and 2026-10-31,
  where they said "ran once". `docs/session-kv-cache.md` adds the measure on
  that run (`ministral3:14b`, n = 3): a second turn's first content at 0.321,
  0.421 and 0.472 s continued, against 1.114, 3.028 and 8.872 s without a
  conversation, for turns of 4,590, 8,590 and 16,590 tokens.
  `docs/benchmarks.md` adds the run's row (first token 1.200 s on the short
  prompt) and its prompt ladder up to 8,048 tokens, from the
  rows in `bench/results/2026-10-31-h100-tdx-cc/`, which `summarize.py` now
  reads (ladder, `kv-cache.jsonl`). `docs/limitations.md` lists the seven
  H100 runs of CUDA inference in cloud mode. SECURITY.md records the `cargo
  audit` and `cargo deny check` of 2026-10-31.
- The relay carries the caller-sealed stream (2026-10-31): `POST
  /v2/e2e/chat` on its local endpoint takes `message/ohttp-chunked-req`
  and passes the TD's `message/ohttp-chunked-res` on frame by frame, as the
  TD writes it, opening nothing; it bounds a stream by its cadence's bytes,
  30 s between frames and 15 min in all, breaks the body on a cut and
  counts each by its code in `/x0ne/v1/status` (`sealed_streams`); a
  request over its largest gets 413 `sealed_request_too_large`. The wasm C
  ABI streams (ops 6, 7, 8) and `js/x0ne-sdk.mjs` has `chatStream`.
  Synthetic evidence only: no sealed stream has crossed a relay on hardware.
- `FEATURES.toml`, the feature list, and `FEATURES.md` written from it by
  `ci/features.py` (2026-10-31): one line per feature with its level (measured
  on hardware, dated by the first run of `docs/hardware-runs.md` that exercised
  it; tested; prototype; planned; replaced), its proof and its limit. `make ci`
  runs the step `features`: the file's rules (plain words in titles and
  sentences, a run date for every hardware entry, no task number or commit
  hash) and a stale `FEATURES.md` refused. The x0ne.co site reads the same file.
- `x0ne-engine cloud up` shows the relay's verdict lines whole, up to 1000
  characters, control characters still replaced (2026-10-31): the Image
  line of that day's H100 run, 321 characters, was cut at 300 before its
  RTMR0 clause, and a check reading it stopped the run. The run, the first
  with RTMR0 pinned on a TD, is in `docs/hardware-runs.md`.
- A conversation's KV cache kept between its turns, on request
  (2026-10-30, `docs/session-kv-cache.md`). `"x0ne": {"conversation":
  "new"}` opens one and the answer carries `x0ne.conversation.handle`, 32
  bytes the TD drew; the next turn sends that handle with its whole history
  and the TD computes only the tokens past the prefix it kept, compared id
  by id. A handle serves one turn, on the route that issued it. One
  conversation is resident at a time, zeroed before any other request runs,
  after 300 s without a turn, after `"end_conversation": true` and after a
  turn that fails. Such a turn signs `kv_cache_shared_between_requests:
  true` and a `context` block (turn, exact tokens reused, a commitment to
  them and one to the handles); the relay and x0ne-sdk refuse a receipt
  that hides it or signs one the request did not ask for. The host learns
  from timing which turns continued a conversation: accepted, and written
  in `docs/limitations.md` and THREAT_MODEL.md. OLMo 2 and 3,
  x0ne Core and the lab server refuse a conversation with a 400. Clearing a
  Qwen3 or Ministral 3 cache now writes zeros over it before dropping it,
  on every request, and growing it zeroes the old buffer. A turn that
  outgrows the cache kept grows it to its reservation, which the served
  context bounds, not to twice its size. Measured on the CPU, Qwen3-0.6B,
  n = 3: a second turn of 4 102, 8 198 and 16 390 tokens answers its first
  token in 1.85, 4.46 and 12.3 s continued, 79.4, 356.8 and 1 722 s from
  token 0 before this change (medians, other jobs on the machine).
- A conversation asked on the caller-sealed stream (2026-10-31). The TD
  served such a turn as a request without a conversation, and the SDK's
  `PendingStream::finish` did not check the context block, so the ask was
  dropped unseen; a whole answer's check did refuse it. The sealed stream
  now serves the conversation with its signed `context`, as the clear
  stream does, and `finish` holds the receipt to the conversation asked:
  no context without one, with one the flag, the context and the handle
  the final chunk hands back, which `StreamAnswer::conversation` carries
  once checked. A model that keeps no conversation refuses one inside the
  stream, 400 by name. In the backend, a panic in the middle of a turn
  zeroes the cache at once rather than when the next request takes the
  poisoned lock, and that request clears the poison: before, every later
  lock took the recovery branch and no conversation continued until a
  restart. The largest real `x0ne` block, which sizes a sealed stream's
  final chunk, now counts a conversation's context and handle: 10747
  bytes, 722 more. The docs restrict the zeroing to Qwen3 and Ministral 3 (OLMo's
  cache is dropped, not zeroed), say that CUDA zeroing is candle's
  `const_set` not yet run on a GPU, and that a handle presented twice
  opens a new conversation that evicts the first.
- RTMR0 is pinned, never only reported (2026-10-31). The relay and the SDK
  admit an image reference only with `rtmr0.policy` `gce-endorsed`: a
  `report` reference is refused when loaded, before anything is created,
  with the new code 104
  (`reference::EXIT_RTMR0_UNPINNED`; `x0ne-engine cloud up` shows it as
  95 with the relay's reason). Every verdict fetches the firmware binary
  Google's endorsement names and pins RTMR0 to the reference's events with
  that binary's configuration volume; `reference::check_image_with` takes
  the measured binary, and the lab's replay of recorded runs is the named
  `check_image_rtmr0_reported`. The SDK's collateral gains
  `gce_firmware_b64`, the binary the carrier fetches from
  `attest::gce_firmware_url` (the relay's `/v2/e2e/collateral` carries it;
  a relay from before serves none, and the SDK refuses its collateral at
  `measurement`); the SDK measures it (`tdvf::verify_endorsed`) and refuses
  it withheld or swapped; `Policy::pinned_rtmr0` and the ABI's `rtmr0_hex`
  pin RTMR0 on top; `VerifiedQuote`/`VerifiedKey` carry
  `firmware_sha384_hex`; `warnings` is empty; a `test-anchor` build takes
  `gce_root_der_b64` in the ABI and `Policy::with_firmware_measured_elsewhere`
  for a replay without the binary, as it takes Intel's test root; a release
  build refuses both. The owner's key policy may
  name `rtmr0` per image (`"gce-endorsed"` or a value). The published
  x0ne-cvm 0.2.x references are `report`: none is admitted until a
  `gce-endorsed` one is published (0.2.7's). Measured on 2026-10-31 on
  Google's binary `53c558fe…` and the boot of 2026-10-18: it passes with
  RTMR0 pinned, as it did on 2026-10-17's log.

- The caller-sealed path streams (2026-10-30, docs/sdk-e2e.md step 6).
  `Client::seal_chat_stream` seals a chat request whose `stream` is `true`
  as chunked Oblivious HTTP (draft-ietf-ohai-chunked-ohttp-08, tested
  against its appendix A), and `PendingStream` opens the answer chunk by
  chunk; the TD answers it on `POST /v2/e2e/chat` under
  `message/ohttp-chunked-req`. Every chunk carries the same plaintext
  length, one every tick, the first a tick after the request, and their
  count is a power of two from 16, refusals and failures included: the
  carrier sees the count, so the answer's duration to a factor of two and a
  bound on its length, its length to a factor of two as well when the text,
  not the model, sets the count; not the text, its pace or its outcome. The
  model's turn, and the queue place it holds, end at the same power of two
  of ticks after the request: two short streams asked together, the second
  ends at 32 chunks instead of 16 (measured 2026-10-30). The cadence is the
  session config's new optional `e2e_stream` (`chunk_bytes` 128 to 4096,
  `tick_ms` 20 to 1000; 256 and 100 when absent, a config without it keeps
  its bytes and digest). A stream that could end past the session's end less
  60 s is cut at the last power of two before it, or refused without running
  the model. The SDK refuses a chunk of another size, out of order, replayed
  or altered, and a stream without its final chunk; the receipt of the final
  chunk is checked over the whole text and against the decoding the question
  asked, as a whole answer's, and the TCB disclosure under `strict`; the
  deltas the final chunk carries come back from `finish`
  (`StreamAnswer::final_deltas`). The SDK bounds a stream's count of chunks
  by its session's end as the TD does (`sealed_stream::cap`), and the TD
  refuses a request chunk of less than 16 KiB but the last before opening
  any. The deltas `PendingStream::push` hands out before `finish` are
  `UnverifiedDelta`s: not verified, and named so. A whole request asking to
  stream is still refused, and a chunked one that does not. Not done: the
  relay does not carry chunked requests, the browser ABI has no streaming
  call. API: `ohttp` gains the chunked request and response; `bhttp` an
  indeterminate-length response reader; `e2e::Gateway::open_stream`,
  `MAX_SEALED_STREAM_REQUEST`, `E2eError::Stream`;
  `CloudConfig::e2e_stream`; `sealed_stream`.

- `up` ends its wait when systemd gave up on x0ne-infer: a status block with
  `ActiveState=failed SubState=failed` after an exit code other than 0, as
  an image whose unit sets `RestartPreventExitStatus=` prints it, ends the
  wait whatever the code and `NRestarts`; systemd's start limit prints the
  same fields. `td_console` counted restarts only, so an exit 103 that
  systemd did not restart left `up` waiting to its boot deadline, then exit
  93. `td_console::Refusal` gains `gave_up` and `reason()`: for a code the
  list does not name, the restarts and the last exit.

- `up` reads a status block of x0ne-cvm 0.2.7 (2026-10-30). Since
  2026-10-27 x0ne-OS prints systemd's fields only on the serial console, no
  `infer_tail=`; `td_console` ended the wait only on a tail, so a final exit
  of x0ne-infer (2, 65, 95, 101…) left `up` waiting to its boot deadline,
  about 12 min on an H100, then exit 93. A block now ends the wait at its
  `end` line on a final code alone, and `up` prints what the code means;
  an older image's tail still gives x0ne-infer's line, and 76 and 77 still
  need its words. `td_console::Refusal::line` becomes an `Option`, and
  `td_console::why` gives a code's meaning.

- x0ne-infer exits 103 when NRAS refuses the key of `--nras-key-file` (401
  or 403 to a call that carried it, 2026-10-30). It exited 75, which may
  pass: under `Restart=on-failure` the TD called NVIDIA with the refused key
  every 10 s, and `up` waited to its deadline. 103 is final in `td_console`.
  Without a key, a 401 or 403 stays 75, as do NRAS's 5xx, 429 and network
  errors. `nras_http::KeyRefused` is the error `attest_gpu` returns for it;
  `attest_v2::EXIT_NRAS_KEY_REFUSED` is 103.

- An NRAS key is 16 characters or more, in `up`'s parser and in
  x0ne-infer's (2026-10-30). The refusal NRAS sends back is printed with
  each copy of the key replaced, and a key of 1 to 3 characters masked
  ordinary text in it.

- The `x0ne-engine` package is the client alone (2026-10-30): `x0ne-engine`,
  `x0ne-engine-cloud` and `x0ne-engine-proxy`. It also shipped `x0ne-infer`,
  the server of the TD, which has no use on a client machine (16.6 MB of
  the 38.0 MB of binaries it installed, measured on 2026-10-30), and so
  conflicted with the `x0ne-infer` package; the two now install side by
  side; the `.deb` goes from 9.9 MB to 5.3 MB. `x0ne-infer` stays its own
  package, built by `make deb` as before.
  `ci/deb-verify.sh` turns red on `/usr/bin/x0ne-infer` in `x0ne-engine`,
  `make deb-check` requires its absence and checks the `--version` of
  `x0ne-infer` from its own package, and `tests/cloud_source_sweep.rs`
  refuses it in `ci/deb/x0ne-engine.ctl`.

- `make deb` builds outside the caches of `make ci` and `make run-fixtures`
  (2026-10-30). The release build compiled in `$CI_CACHE/target`, which
  `make run-fixtures` also writes, with the sccache `make ci` fills: a
  `build.rs`, a test or an example could leave there what the `.deb` then
  shipped. Each release build now compiles in a new, empty directory under
  `DEB_TARGET` (default `$CI_CACHE/deb-target`), removed after, without
  sccache; `DEB_SCCACHE=1` shares it again and `deb.json` records it.
  `make deb-repro` makes both of its builds that way; `$CI_CACHE/target-repro`
  is no longer used. Measured on one commit: 102 s instead of 79 s, and the
  same three `.deb` byte for byte.

- An NVIDIA API key for NRAS (2026-10-30). NVIDIA says API keys "will be
  required in the future for all production deployments". `x0ne-infer
  --nras-key-file <file>` reads one before any evidence (exit 101 on a
  refused file) and sends it as `Authorization: Bearer` on the attest call;
  the JWKS fetch stays anonymous, and a refusal NRAS sends back is printed
  with the key replaced. `x0ne-engine cloud up` and `run` take
  `--nras-key-file <file>` (mode 0600 or stricter, read with the command
  line) and hand the key to the VM in its own metadata item,
  `x0ne-nras-key`, never in `x0ne-config`, whose bytes are hashed into the
  quote and published. Neither prints the key, its file's path in a
  refusal, nor a Google error that quotes it. The CVM image reads the item
  since x0ne-cvm 0.2.7; an older image calls NRAS without the key
  (docs/cloud.md, "The NRAS key"). `nras_http::attest_gpu` takes the key as
  a third argument; `attest_v2::SystemEvidence` gains `nras_key`.

- `x0ne-engine cloud up` and `run` open the VM's tcp:443 to this machine's
  public IPv4 address alone (2026-10-30). The firewall rule admitted
  `0.0.0.0/0`: anyone who found the VM's address could open connections,
  which mutual TLS refused, each holding one of the TD's handshake slots
  (10 s, 256 in flight, unchanged). The address is asked of Google's name
  server (`ns1.google.com`, TXT `o-o.myaddr.l.google.com`) before the quote
  and printed on a `Firewall:` line; no public address found is exit 91,
  with nothing created and no fallback to `0.0.0.0/0`. `--allow-from <CIDR>`
  (IPv4, repeatable) names the sources instead, for a NAT whose outgoing
  address moves or a network that blocks DNS; `--allow-from 0.0.0.0/0`
  restores the old rule, printed in yellow. A session whose client address
  changes loses its connections to the VM (docs/cloud.md, "The firewall
  rule").

- `make coverage`: test coverage per crate, held to a committed baseline
  that only goes up (2026-10-30). The tests are built and run with the
  workspace members under `-C instrument-coverage` (cargo's
  `RUSTC_WORKSPACE_WRAPPER`) and the features of `make ci`, in a no-network
  container that adds to the CI image the `llvm-tools` of the pinned
  toolchain (`llvm-profdata`, `llvm-cov`), outside the caches of `make ci`
  and under its build lock; it is not a step of `make ci`. Red when a test
  fails or a crate loses more than 0.2 point of lines or regions against
  `ci/coverage-baseline.json`; `make coverage-update` raises the baseline.
  A file two crates compile through `#[path]` counts once, under the crate
  that holds it. First baseline: 91.25 % of lines and 90.71 % of regions
  over the five crates, from 89.01 % of lines (x0ne-engine-cloud) to
  96.62 % (x0ne-confidential). One run took 146 s on an empty target
  (build 73 s, tests 71 s) and 74 s warm, lock wait apart; runs of one code
  differed by 0.03 point at most. Doctests are not counted (nightly only).
  See `docs/ci-local.md`.

- The caller-sealed path's key document binds the TD's session config
  (2026-10-30). Its quote's `report_data` named the OHTTP key, the caller's
  nonce and the receipt key only: before sealing, the caller saw neither
  the model the TD was configured for, nor when its session ends, nor the
  relay's TLS key. The binding now also takes the TD's boot binding (its
  boot nonce, SHA-256 of its TLS key, SHA-256 of its session config's exact
  bytes), the key document carries those bytes, and `attest::verify_key`
  returns the config (`VerifiedKey::session_config`, also in the ABI's
  verify summary) with the boot nonce and the TLS key's digest. A new last
  step, `session` (88), refuses a config whose `attest` is not the
  policy's, or that ends within 60 s of `now`; `Client::seal_chat` refuses
  at the same edge, as the relay refuses new requests then. Breaking, with
  no compatibility kept: labels `x0ne-e2e/v2/ohttp-key` and
  `x0ne-e2e/v2/ohttp-gpu-key`, schema `x0ne-e2e/key/v2`; a v1 document is
  refused at `schema`, and an SDK before this refuses a v2 document by its
  field `session_config_b64`. API changes: `e2e::key_binding` and
  `key_binding_gpu` take an `e2e::Boot`; `KeyDocument` gains
  `session_config_b64`, `boot_nonce_hex`, `tls_spki_sha256_hex`;
  `e2e_gateway::E2e::from_seed` takes the boot binding and the config's
  bytes, and its `report_data`, `gpu_nonce` and `document` no longer take
  the receipt key. The model's catalogue name is shown, not mapped to the
  digest the caller pins (a new line of `x0ne_sdk::LIMITATIONS`).

- `docs/benchmarks.md` and `bench/results/` (2026-10-30): every speed
  figure whose rows were kept, with its machine, build, prompt, n, spread,
  date and raw data, recomputed by `bench/results/summarize.py`. H100 in a
  TDX guest with the GPU in CC mode, through the relay: `qwen3:8b`,
  `qwen3:32b` and `ministral3:14b`, 2026-10-17 to 2026-10-28. The page
  lists what was not measured, the cost of confidential computing first.
  `docs/related-work.md` points to it.

- The caller-sealed path's replay window no longer goes back with the TD's
  clock (2026-10-30). `e2e::ReplayGuard` judged a request's window on the
  TD's wall clock, which the host sets: once that clock passed a request's
  window its entry was dropped, and with the clock set back the same sealed
  request was answered a second time (still sealed to its caller; one more
  size and timing sample for the host). The window's old edge now follows
  the highest time the guard has seen, and an entry is dropped only past
  it. A clock pushed forward makes the TD refuse honest requests until real
  time catches up, a denial the host could already cause.

- The caller-sealed path through the relay (2026-10-28, prototype). The
  relay's local endpoint carries `GET /v2/e2e/key`, `POST /v2/e2e/chat`
  and `GET /v2/e2e/collateral` for a TDX session, behind its Bearer: it
  forwards the key document and the sealed messages as they came, serves
  Intel's and Google's collateral from its own fetches (both of Intel's
  updates), and holds no key that opens a sealed message. A GPU session's
  key document carries NVIDIA's verdict (`nras_answer`, `nras_jwks`),
  fetched by the TD for that document's nonce after the quote; NRAS down,
  503 and no document. x0ne-sdk now judges a key document as the relay
  judges its session: Intel's collateral under the relay's TCB policy
  (`transparent` by default, `strict` on request, the same disclosure
  returned with the verified key, every receipt held to it under
  `strict`), and the image reference admitted by the relay's own function
  (`reference::admit_offline`): signed by the archive key the build pins
  (99), shown in the log it pins under a fresh witness quorum (100).
  Before the archive key is pinned, a build admits no reference. API changes:
  `attest::Policy` takes an `AdmittedReference` (`attest::admit_reference`)
  and a `tcb_mode`; `Collateral` gains the `standard` TCB info and QE
  identity; `KeyDocument` gains `nras_answer` and `nras_jwks`;
  `Pending::open_verified` takes `now`. The ABI requires
  `reference_sig_b64`, `reference_tlog_proof` and, in op 3, `now`, takes
  `tcb` and, in a `test-anchor` build, `reference_keys: "test"`, and returns
  a refusal's relay exit code as `code`. A caller from before reads a CPU
  key document as before and refuses a GPU document and the new collateral
  by the unknown field's name; an ABI caller from before is refused by the
  fields it lacks. `js/x0ne-sdk.mjs`: `connect` takes `{ headers }` for
  the relay's Bearer. Tested on synthetic evidence only. x0ne-sdk now
  depends on `sha1` (OpenPGP fingerprints), already in the workspace lock:
  no new package.

- `x0ne-engine cloud image delete <x0ne-cvm-…>` (2026-10-30): the
  image `image import` made is deleted without gcloud, after "yes" or with
  `--yes`. Only an `x0ne-cvm-*` name carrying the label
  `x0ne-engine=image`, never one a VM boots from (a disk made from it and
  attached to a VM: exit 91, the VM named); a missing image is said, exit 0;
  a deletion Google does not confirm is exit 94 with the gcloud command.
  `image import` now names this command where it named gcloud. Tested
  against the fake Google Cloud only.

- NVML judges the GPUs before their evidence is read (2026-10-30).
  `x0ne-infer` reads each GPU's architecture (`nvmlDeviceGetArchitecture`)
  and refuses, exit 74, when it is not the one `--gpu-arch` names (HOPPER by
  default, BLACKWELL), instead of sending NRAS the claim unchecked. The CC
  state (`nvmlSystemGetConfComputeState`: on, production, devtools off),
  judged until now for the e2e key document only, is judged on every path:
  `run`, the cloud TD's session and its key document. One function,
  `attest_v2::judged_gpu_evidence`, is the only way to the reports. Tested
  against a simulated NVML; a real H100's answers to the two calls are read
  on the next run on one.

- Three wrong texts of the CLI (2026-10-30). `x0ne-infer --help` no longer
  prints a price for `--attest cpu` ("about 0.24 $/h against 3.72 $": an
  estimate of 2026-08 against a rate the run of 2026-10-14 had measured at
  6.55 $/h); the price is the quote's, read at run time. `x0ne-engine cloud
  --help` says `up` and `run` serve a catalog model with a pinned
  served-model digest, sharded or not, where it said "in one weight file".
  A tokeninfo request that gets no answer (offline, DNS, TLS) is said as a
  network failure, no longer as "Google refused the token" (exit 91 as
  before).

- TCB policy, transparent by default (2026-10-28). The TD and the relay
  accept a TDX platform and its QE that Intel's `standard` tcbInfo and QE
  identity (evaluation 20 or later) rate UpToDate or SWHardeningNeeded, and
  also read Intel's latest (`update=early`, evaluation 22 or later) without
  refusing on it. What the latest says is named: the platform's TCB date,
  its status, the advisory IDs Intel lists against its level, its TDX
  module and its QE, in the attestation document (`tcb`), the relay's
  verdict (`tcb` and the last summary line), every signed receipt (optional
  field `tcb`, schema `x0ne-infer/tcb-disclosure/v1`; a receipt without it
  verifies as before), `/x0ne/v1/status` (`tcb`, `tcb_last_receipt`) and the
  client's VERIFIED line. When the latest cannot be read, the line says so
  and names no advisory. This mode discloses; it does not refuse a platform
  that lacks the fixes it names. `--tcb-policy strict` (relay, `x0ne-engine
  cloud up` and `run`) refuses as every verdict did since 2026-10-22, and
  ends a session whose receipt names a view it would refuse (76);
  `--min-tcb-evaluation` implies it. The relay's `config` event names the
  mode; the lifecycle refuses a relay looser than asked (95). On SEV-SNP, a
  bulletin is imposed once a year old and named before under
  `transparent`, every bulletin imposed under `strict`; the bulletins'
  dates are constants of `snp.rs`. Measured on Intel's answers of
  2026-10-28: the GCE a3-highgpu hosts of FMSPC `00806f050000` are UpToDate
  under evaluation 20 and OutOfDate under 22 (INTEL-DOC-10003,
  INTEL-SA-01439, INTEL-SA-01442). Each x0ne block of a stream grows by
  about 2.3 KB. No new dependency.

- `make ci` lints as the GitHub `clippy` job does: `-D warnings`, then the
  `PEDANTIC` list of `.github/workflows/ci.yml` (`clippy::pedantic` minus 34
  allowed lints), read by `ci/clippy-pedantic.sh`, one list for both CIs. A
  list the script cannot read fails the step; `ci/tests/ci-sh.sh` tests it.
  On the tree of 2026-10-29 the list found 89 remarks of 26 lints that only
  GitHub would have reported. 77 are fixed in the code; 12 are allowed where
  they stand, each with its reason: the forced inlining of the oblivious
  tokenizer's branch-free helpers, serde's `skip_serializing_if` signature, a
  result fallible only with `cuda`, the four switches of `converse`, a permit
  held unread, the scripted model's panic, an async test helper its callers
  await. Visible changes: `OwnerKey`'s `Debug` ends with `..` (the policy
  digest was already left out), and the probe's HTTP reads go through a heap
  buffer instead of a 16 KiB one held in each future.

- Dependencies build optimized in the dev and test profiles
  (`[profile.dev.package."*"] opt-level = 2`); the workspace crates stay at
  opt-level 0 with `debug_assertions`. `cargo test --workspace --all-targets`
  built from cold in 78 s instead of 59 s (one build each), then ran in 71 s
  instead of 126 to 152 s, the 987 tests of the x0ne-infer lib in 35 s
  instead of 88 to 110 s (3 runs each; CI image, 24 jobs, no sccache,
  2026-10-30). The release profile is
  unchanged, and `tests/cloud_source_sweep.rs` holds the new table to the
  opt-level alone.

- AMD SEV-SNP verdicts in the relay, client side. A `--reference`
  with schema `x0ne-engine/snp-reference/v1` (signed by the archive key and
  shown in the transparency log, like the TDX reference) pins products, a
  TCB floor raised over the default of AMD's bulletins, SMT, the cloud
  providers whose VLEK is accepted and the predicted launch digests. The
  relay then verifies the document and each connection's report: the
  VCEK or VLEK chain to the pinned ARK, ASK or ASVK, AMD's CRL fetched from
  KDS (Date within 300 s), the floor, DEBUG, migration and VMPL refused,
  SMT refused unless written, `MEASUREMENT` among the predictions,
  `REPORT_DATA` bound as on TDX, and the GPUs through NRAS on a nonce over
  the report's signed bytes. A session pins one TEE: TDX evidence under an
  SEV-SNP reference, or SEV-SNP evidence under a TDX one, is refused (88),
  with no fallback. Sealed weights (`--model-key`, 89) and the SDK's
  caller-sealed path stay TDX only. A genuine Azure paravisor report is
  refused by the client path (test). No SEV-SNP machine has run this code.
  Documents gain an optional `snp` field, omitted for TDX. No new
  dependency.

- `response_format: json_schema`, and the decoding signed in the receipt
  (2026-10-30). Both servers and the sealed path read `response_format`:
  `text`, or `json_schema` with a schema of the subset `json_schema.rs`
  compiles (`type`, `enum`, `const`, `properties`, `required`,
  `additionalProperties: false`, `items`, `minItems`, `maxItems`), each
  token masked to keep the answer a document of it; any other keyword, a
  schema past a bound (16 KiB, 10 levels, 512 subschemas, 64 properties,
  256 enum values), `json_object`, `stop` beside a schema, and a tokenizer
  whose decoder is not `ByteLevel` or `Fuse` get a 400 naming it before
  the model runs. The answer takes at most one space between two tokens
  (Outlines' default); numbers are bounded (18 digits before the point, 2
  of exponent). Receipts gain two optional signed fields: `sampling`
  (`temperature`, `top_p`, `seed`) when the answer samples,
  `json_schema_sha256_hex` under a schema; a greedy answer without a
  schema signs the same bytes as before. A seed the server draws is now
  below 2^53. The TD checks the text against the schema before it signs;
  the relay and x0ne-sdk hold every receipt to the request sent (sampling,
  seed, schema digest, text) and stop (65) or refuse otherwise.
  Compatibility: a relay from before refuses a receipt that carries either
  field (it re-serializes the receipt without them, and the bytes differ
  from the signed ones); an SDK from before checks the signature over the
  signed bytes and accepts such a receipt without reading the two fields.
  A relay or SDK from now refuses a sampled answer from a TD from before,
  whose receipt signs no `sampling`. Mask cost on Qwen3-0.6B (release
  build, Ryzen 9 7900X): the vocabulary's table 79 to 104 ms once per
  loaded model, 144 µs per token on average, 343 µs at worst. Tested on
  the tiny qwen3 fixture, synthetic evidence, and `x0ne-infer-lab` on
  Qwen3-0.6B on the CPU; no TD run.

- AMD SEV-SNP guest: x0ne-infer serves from an SEV-SNP guest. configfs-tsm's
  `provider` names the evidence: `sev_guest` gives a report (0x4A0 bytes)
  followed by the VCEK or VLEK that signed it, taken from the auxblob's
  certificate table, else from `/run/x0ne/snp-vcek.der`; an unknown or
  missing provider, a report of another length, one that does not parse or
  names no signing key, a malformed table: no evidence, exit 64. The guest
  verifies its own report to a pinned AMD root and AMD's CRL before it
  binds a socket; the CRL is read from `/run/x0ne/snp-crl.der`, and without
  it the guest does not serve (exit 76) (`verify::cryptographic_snp`, and
  with the GPU product
  `cryptographic_snp_with_gpu`: the report and the NRAS token for the same
  binding); DEBUG, a migration agent, VMPL other than 0, another binding or
  another GPU nonce: exit 65. `REPORT_DATA` is the TDX binding
  (`BindingV2::snp_report_data`, `BindingV3` per connection). The
  attestation document and each session document carry it as
  `snp.evidence_b64` with an empty TDX quote; the session GPU nonce hashes
  the report's signed 0x2A0 bytes. No event log, no Intel PCS: the standing
  is not renewed and lapses after 24 h. Sealed weights (exit 96) and
  `/v2/e2e/key` (501) stay TDX only. The relay reads `snp` under an SEV-SNP
  reference (above); no SNP guest has run this code. The README's statement
  stands.

- `x0ne-engine snp-measure` and `snp_launch`: the SEV-SNP launch measurement
  of a QEMU guest (OVMF with its SEV metadata, kernel hashes table, one VMSA
  per vCPU), predicted offline; equal to virtee/sev-snp-measure 0.0.13 on
  seven generated cases and on our AmdSev firmware with the x0ne-cvm UKI.

- Loading a model logs which default system message a chat without one
  gets (release digest, length, sha256), or that none is added.

- SECURITY: config.json sizes are bounded at parse, in every family:
  layers, heads, key-value heads, `head_dim` (even), hidden, intermediate,
  vocabulary and positions, heads x `head_dim` and positions x `head_dim`.
  u64::MAX layers panicked, 2^40 layers aborted the process on an
  allocation, a 2^62 `head_dim` panicked at load. A RoPE base or norm
  epsilon at or below zero, a YaRN factor below 1 and a negative Ministral 3
  query-scale beta are refused; they were served as numbers.

- SECURITY: a weight stored as anything but BF16, F16 or F32 (an integer,
  FP8) is refused when read, in every family, served and lab paths alike.
  It was cast to a float in silence: quantized storage without its scales,
  served as another model. The lab no longer loads Ministral 3's vision
  tower, which it dropped after loading. The pinned releases measured are
  all BF16 (qwen3:1.7b not measured: no copy at hand).

- SECURITY: a tokenizer.json in which a marker the family's chat template
  writes is not a special added token is refused at load, in every family.
  As a plain word, a message could type it and write a turn of another role.
  Before, Ministral 3's `</s>` alone was checked, by name, which a plain word
  satisfies. The tokenizers the catalog pins all pass.

- Ministral 3 Instruct 2512 (Mistral AI, Apache-2.0), text model, BF16:
  catalog entries `ministral3:14b` and `ministral3:8b` with their served
  digests pinned. `arch.rs` reads `ministral3` alone or inside its
  vision-language envelope (`Mistral3ForConditionalGeneration`,
  `text_config`, tensors under `language_model.`); the vision tower's tensors
  are accepted and never read, any other tensor is refused at load. YaRN with
  `mscale` as transformers' `get_mscale`, Llama 4's query scale; a
  `quantization_config`, a sliding window, an unknown RoPE type or key is
  refused. `ministral3.rs` runs on the Qwen3 fork's in-place KV cache and
  matches transformers 5.19 on tiny random models: logits within 7.0e-6,
  attention 5.5e-6, greedy tokens, and 16448 positions with the 14B's real
  RoPE, where leaving the query scale out moves the logits by 0.18. With
  its real weights, pulled and checked, on the CPU in F16 against
  transformers in F16: same ids, same top token at the last 120 positions,
  same 32 greedy tokens on four prompts, logits within 0.26 (8B) and 0.60
  (14B). The servers' own dtypes (F32 on the CPU,
  BF16 on the GPU) are not part of this comparison. The chat template is the release's
  `chat_template.jinja`: text and token ids equal transformers', on the
  published tokenizer.json. Its default system message is given to the two
  pinned digests only and keeps `{today}` and `{yesterday}` as written: a
  prompt never depends on the host's clock. The template writes `<s>`; the
  post-processor adds none (`Prompt::mark_specials_written`). `[INST]`,
  `[/INST]`, `[SYSTEM_PROMPT]`, `[TOOL_CALLS]`, `<s>` or `</s>` typed in a
  message stays text. `</s>` ends an answer; a tokenizer without it is
  refused at load. Token ids compared with mistral_common 1.13.0, Mistral's
  reference tokenizer, on 307 conversations: 279 equal, 4 differ only by the
  spaces it cuts at the end of an assistant turn (the published template
  keeps them), 24 it refuses (a system turn after an assistant turn). The
  README's statement stands.

- SECURITY: a transparency log pin that names one witness key under two
  names, or the log's own key as a witness, is refused like a missing pin
  (C2SP `tlog-policy`, `tlog-cosignature`): a cosignature does not sign its
  cosigner's name, so that key counted once per name toward the quorum, and
  the log could cosign its own checkpoints. No log is pinned yet
  (`transparency::RELEASE` is `None`); the check holds the first pin.

- The caller-sealed path attests the GPU. On a `cpu+gpu` session
  the TD's key document carries each H100's report, read for a nonce derived
  from the caller's, and its certificate chain, and its quote binds them
  (`x0ne-e2e/v1/ohttp-gpu-key`); the 404 of GPU sessions is gone. x0ne-sdk
  takes `attest` (`cpu` or `cpu+gpu`, required in the ABI), builds NVIDIA's
  NRAS request (op 5), which the carrier forwards blind (`/v2/e2e/nras`),
  and checks NRAS's answer at a new last step, `gpu`, with the relay's own
  code (`nras.rs`): signature under NVIDIA's pinned intermediates, nonce,
  verdicts, debug, per-GPU tokens and `submods`, expiry and `nbf` (now read
  by the relay too), and each `ueid` against a chain the quote bound. The
  TD reads NVML outside the quote lock, and only from GPUs NVML says are in
  production CC with devtools off. Tested on a simulated NVIDIA, NVML and
  NRAS only, never on an H100; the README's statement stands.

- The TD's e2e key document carries the TD's event log (`ccel_b64`), the
  bytes its attestation document carries for the relay
  (`CloudState::ccel`): x0ne-sdk replays it since its alignment on the
  relay, and refused every key document without it at `measurement`.
  Tested on synthetic TDX evidence only (`e2e_td_tests`); the README's
  statement stands.
- An error quotes at most 64 bytes of a field name or JSON path of the
  request, cut on a character (`openai::error::quoted`): the validator's
  unknown fields, `messages[].`, `x0ne.` and `stream_options.` names, and
  the path in axum's JSON syntax error. A name of 20001 bytes made the TD's
  padded refusal 20480 bytes, where a 200 is 16384; 16384 now, on the TD
  served directly and the cloud TD (2026-10-27).

- Every refusal of `/v1/chat/completions` on the TD that names part of the
  request leaves as a whole answer's refusal: its status and message, padded
  to 16 KiB with a head of a 200's length, a second after the request. That
  is a stream's refusal before its turn (the validator's, a model not served
  here, empty messages, an adapter, a lease expired) and a body axum's JSON
  extractor rejects (400 naming where the JSON broke, 413, 415). They left
  at once, unpadded: a stream naming an unknown field of 4 or 400 bytes got
  a 400 of 264 or 660 bytes, a body whose JSON broke after a name of 4 or
  400 bytes a 400 of 162 or 559 bytes, each within 1 ms; 16 KiB at 1.00 s
  for all of them now, on the TD served directly and the cloud TD
  (2026-10-27). A full queue, a full set of open streams and a foreign
  `Host` still get a short status at once, their sentences set by the
  server.

- A stream refused once its turn began, by the backend (a prompt past the
  context, a lease expired at the model, a failure before the first token)
  or by a panic before the first token, leaves as a whole answer's
  refusal: its status and message, padded to 16 KiB with a head of a
  200's length, a size of ticks after the turn began. It left at once,
  unpadded: a 413 of 122 or 130 bytes for prompts of 9 or 123456789
  tokens, a panic's 500 when it happened; 16 KiB at 1.00 s for all three
  now (2026-10-27).

- A field of the wrong type is a 422 that no longer quotes its value.
  serde's sentence did (`invalid type: string "…", expected a sequence`),
  and a stream's refusal left at once, unpadded: 122 and 716 bytes for
  values of 6 and 600 bytes, 111 for both now (2026-10-27). The sentence
  keeps the kind found and the type expected (`openai/request.rs`); one it
  does not know is `a field of the request has the wrong type`. The TD, the
  relay and the lab share this validator.

- A whole answer's panic on `/v1/chat/completions`, the model's or the
  receipt's salt draw after it (no `/dev/urandom`), is contained as on the
  sealed path: a 500 padded to 16 KiB, a head of a 200's length, at the
  turn's end. It unwound to a 134-byte 500 that left when the generation
  ended: 0.30 s and 0.60 s for generations of 300 and 600 ms, 1.00 s for
  both now (2026-10-27).

- The cloud TD serves the caller-sealed path of `x0ne-sdk`
  (`docs/sdk-e2e.md`, step 1): `GET /v2/e2e/key?nonce=` returns a key
  document whose TDX quote binds an OHTTP key drawn at boot and the session's
  receipt key to the caller's nonce, one quote per document under the session
  quote's limits; `POST /v2/e2e/chat` opens a `message/ohttp-req`, admits it
  once, answers it through the attested chat handler (queue place, padding,
  turn cadence, signed receipt) and seals the answer. A request that does not
  open, is replayed, stale or of another type gets one 400 after one second;
  the gateway (`x0ne-infer/src/e2e_gateway.rs`) has no log macro. Both routes
  wait for the model; a `cpu+gpu` session answers 404, its document carrying
  no GPU evidence yet. The simulated bench now runs the same gateway. Tested
  on synthetic TDX evidence only (`e2e_td_tests`): through a carrier that
  records every byte it moves, the question and the answer appear in none of
  them, and the caller refuses a flipped quote, a swapped key, a wrong pinned
  measurement and an altered request or answer. `make e2e-local` runs it
  with the wasm32 build in Node and Qwen3-0.6B on CPU (measured 2026-10-26:
  the sealed answer equals what the model generated). Not on TDX hardware;
  the README's statement stands.

- The sealed path (2026-10-27): a panic of the
  model's code on `/v2/e2e/chat` is answered as any failure, a padded 500
  sealed inside a 200 at the turn's cadence, where it was a 500 in clear at
  once; `GET /v2/e2e/key` draws on a quote bucket of its own, so key
  documents no longer close `/v1` to new sessions; the chat route reads the
  largest request the SDK seals (`x0ne_sdk::e2e::MAX_SEALED_REQUEST`, 4 MiB
  and 55 bytes) and no byte more, where axum's implicit 2 MiB refused
  questions the SDK had sealed; the OHTTP private key is held in
  `memfd_secret` (else `mlock`) as the model key's recipient key, exit 97
  without it; a lone surrogate (`\ud800`) in the question is refused by the
  caller before sending and by the gateway at opening, where the TD opened
  it and then refused it. `x0ne_sdk::hpke::PrivateKey` no longer exposes its
  bytes (`to_bytes` removed; `held_by` moves it into caller memory). Tests
  added: refusals bounded from above, requests past the AEAD that are no
  chat request, a request dated ahead. Left, in `docs/sdk-e2e.md`: the
  replay window's clock, the binding's `config_sha256`, NRAS.

- SECURITY: the issuer chain of a tcbInfo and of a QE identity must be
  Intel's: exactly the TCB Signing certificate and the root, the root marked
  CA by basicConstraints, the signer naming it as its issuer (`tcb.rs`,
  sharing `pcs::intel_shape` with the PCK chain; read by the TD, the relay
  and the SDK). Any chain of two or more certificates whose signatures
  verified was taken, so whoever holds one PCK's private key could issue a
  "TCB Signing" end entity under it and sign an UpToDate tcbInfo:
  `verify_live` accepted it (measured on the bench, 2026-10-27), and only
  the root CA CRL check, which requires each collateral signer to be issued
  by the root, refused it (2026-10-27).

- SECURITY: a TDX quote's PCK chain must have Intel's shape: exactly the
  PCK, its CA and the root, each naming the next as its issuer, the CA and
  the root marked CA by basicConstraints and the PCK not (`pcs.rs`, read by
  the TD, the relay, the SSH client and the SDK). Any chain of two or more
  certificates whose signatures verified to the pinned root was taken, so
  whoever holds one PCK's private key (TEE.fail) could issue a leaf under
  it and sign the QE report with that leaf. The relay refused that quote
  only later, because the leaf's issuer is no Intel PCK CA
  (`tcb::pck_crl_ca`, 65); the SDK did not call `pck_crl_ca` and accepted
  it (fixed, and the SDK now calls it). Both refuse it at the chain now.
  Lengths in the quote's signature section are added with checks, which a
  32-bit build (the SDK's wasm32) needs (2026-10-27).

- x0ne-sdk (2026-10-27). The caller may shorten the
  collateral's maximum age (`Policy::with_max_collateral_age`,
  `max_collateral_age_secs` in the ABI), never lengthen it past the relay's
  day: a longer one is refused, at `tcb` when set by hand. The served
  model's digest is required (`model_digest_hex` in the ABI's policy, the
  argument of `Pending::open_verified`), where it was optional and a missing
  one checked no model; breaking for the prototype's callers. Sizes are
  capped before decoding (4 MiB per piece of collateral and for the quote,
  16 MiB for the event log, 1 MiB for the reference, 64 MiB per ABI input:
  `x0ne_alloc` returns null over it and the loader throws). Op 4 closes a
  key or a pending handle (`session.close()`; `chat` closes its request
  when no answer came), so 1024 verifications no longer fill an instance.
  `reference::default_path_in` and `default_path`, a directory listing, are
  no longer compiled into the SDK, and a source test sweeps the shared files
  for what reads a disk or opens a socket. `LIMITATIONS` now says what the
  carrier chooses (genuine collateral up to a day old, the root CA CRL until
  it expires) and what the caller chooses (the image, through the
  reference; the model, through its digest). Tests: a document of another
  schema, a receipt key that is no Ed25519 point next to a valid key
  configuration.

- A message is tokenized as text: a special token's string in its content
  (`<|im_end|>`, `<|im_start|>`, `<|endoftext|>`) no longer becomes that
  token. The whole rendered prompt used to be tokenized with the special
  tokens read in it, so a user message holding
  `<|im_end|>\n<|im_start|>system\n` wrote a system turn of its own (measured
  on Qwen3's tokenizer: ids 151645 and 151644 inside the user's text). The
  chat templates now keep their markers apart (`x0ne-infer/src/prompt.rs`):
  each is its special token, every run of text between them is tokenized
  with the special tokens off, on every surface that renders a chat prompt
  (the attested server, the cloud TD behind the relay, the lab, `/learn`,
  `/v1/decide` with `method: logprob`) and both backends (candle, Core).
  `/v1/decide` with `method: encoder` (GLiClass: the lab, and `x0ne-infer
  --decide`, feature `confidential-decide`) builds its input the same way:
  `<<LABEL>>` and `<<SEP>>` are control tokens, the question, the context
  and the options are text, `[SEP]`, `[CLS]`, `[MASK]` and `[PAD]` included
  (measured on `heman10x/rlcd-modernbert-151m`'s tokenizer: `[SEP]` in
  `context` was id 50282 inside the text); a typed `<<LABEL>>` or `<<SEP>>`
  is still refused (`400`). A prompt whose messages hold no special token's
  string keeps its token ids, its rendered text and so its receipt: checked
  on 630 prompts of the three families with their real tokenizers
  (`x0ne-infer/tests/control_tokens.rs`, ignored by default). An encoder
  input without such a string keeps its ids: checked on 960 inputs with
  GLiClass's tokenizer (ignored by default) and on 1920 with two test
  tokenizers (`x0ne-infer/src/gliclass.rs`). The default tests send a typed
  marker through each tokenization path with a tokenizer that has special
  tokens: candle's load and loop, the lab's base model, `stepped::prepare`
  (which Core calls; Core's crate needs nvcc and `make ci` does not build
  it), `/v1/decide` with both methods and `/learn`. OLMo 2's role markers
  (`<|user|>`, `<|assistant|>`, `<|system|>`) are plain text in its
  tokenizer and stay typeable (said in the lab's document, which left this
  repository with the lab server).

- `x0ne-engine cloud up` reads the VM's serial console every 15 s until the
  verdict (`instances.getSerialPortOutput`, which needs the IAM permission
  `compute.instances.getSerialPortOutput`, in `roles/compute.viewer`). When
  x0ne-OS's status block shows x0ne-infer exiting on a final refusal after
  at least two restarts, `up` prints the line x0ne-infer gave (cleaned, at
  most 300 characters), saves the console, deletes the VM and exits with the
  new code 97. It used to wait for the boot deadline: 39 minutes after
  creation for `qwen3:32b`, billed. The final refusals are a list with their
  reasons (`x0ne-engine-cloud/src/td_console.rs`): 76 only for Intel's
  rating of the host, not for its PCS unreachable; 75 (NRAS unreachable) and
  96 (pull failed) keep waiting. The console is unverified: it can end the
  wait and nothing else, and a console that cannot be read leaves the wait
  as it was. Found by the GCE run of 2026-10-25, whose second VM the TD
  refused at every exit its console shows (exit 76, 25 restarts in 5 min).

- `measurements/0.2.0-beta.7.json` names the RTMR1 and RTMR2 of the
  2026-10-25 GCE run of x0ne-cvm 0.2.4 (disk tar `03d53a41…`, built from
  the 0.2.0-beta.7 sources of that day, verdict VERIFIED), equal to the
  prediction of that image's build; it named those of x0ne-cvm 0.2.3
  (2026-10-18). Same TEST
  provenance: a release build refuses it (exit 87). That run's event log,
  TD report and reference are kept as fixtures
  (`x0ne-infer/tests/{ccel,reference}`). A second VM of that day was
  refused by the TD itself, its host's TCB level being OutOfDate under
  evaluation 22 (exit 76, `docs/hardware-runs.md`).
- `x0ne-infer-lab` (both binaries, `--backend candle|core`) answers
  `"stream": true`; it used to refuse it with a 400. OpenAI's chunks: the
  role chunk with the 200, one chunk per piece of text as the model gives it,
  the final chunk with `finish_reason` and the `x0ne` block
  (`"confidential": false`, also on the role chunk), the usage chunk with
  `stream_options.include_usage`, then `[DONE]`. Refusals before the first
  token stay the JSON statuses of a whole answer; a failure after the 200 is
  one error event with a fixed message, then the end of the body; a caller
  that hangs up stops the generation at its next token. Unlike the attested
  server, the lab pads nothing and writes each chunk at once: the size and
  timing of its chunks follow the tokens. It is not confidential, so it has
  nothing to hide them for (the lab's document, which left this repository
  with the lab server, said so). The relay's writer of unpadded
  chunks moved to `sse.rs` and serves both; the generation's end is decided
  by one function for the attested server and the lab (`stream::outcome`).
- The binaries that ship are stripped by the build, and a comment no longer
  changes them. The five binaries of the `.deb` packages (`ci/inside-deb.sh`,
  `ci/inside-deb-lab.sh`) and the four of the release archive
  (`scripts/sbom.sh`) build with the Cargo profile `release`, which now keeps
  line tables, then `ci/strip-release.sh` moves the symbols and line tables
  to a debug file, strips the binary with the flags of `dh_strip`, and
  recomputes the GNU build-id over the stripped bytes, in the binary and in
  its debug file, `debug/.build-id/<2 hex>/<38 hex>.debug`. `make deb` stages
  the debug files next to the `.deb`, a release attaches them as
  `x0ne-infer-<target>-debug.tar.gz`, and `gdb -iex 'set
  debug-file-directory <dir>'` reads a core dump with them
  (`docs/ci-local.md`, "Stripped binaries"). Until now `SHA256SUMS.engine`
  and `.engine-lab` named the unstripped files, while the `.deb` shipped the
  output of `dh_strip` (equivs): other bytes. They now name the stripped
  files, and `make deb` checks that each `.deb` ships exactly its binaries,
  by name and sha256 (`ci/deb-verify.sh`): none missing or added, no other
  package, nothing executable outside `usr/bin`. `ci/strip-release.sh`
  refuses, before it touches the file, a binary whose build-id is not one
  GNU note alone in its section. The step `ci-sh` of `make ci` plays both
  scripts on inputs it builds (`ci/tests/strip-release.sh`,
  `ci/tests/deb-verify.sh`), and the step `test-release` tests the profile
  that ships (`--release`). Measured on 2026-10-25 with a comment
  appended at the end of three source files: the loaded sections of the five
  binaries stayed the same, their files did not. ThinLTO renamed 923 local
  symbols of `x0ne-infer` (`.llvm.<hash>`), the linker's build-id covers
  them, and the `.gnu_debuglink` that `dh_strip` adds carries a CRC-32 of
  them. With `ci/strip-release.sh` the five are byte for byte the same. A
  new step of `make ci`, `comment-invariance` (`ci/comment-invariance.sh`),
  builds them twice around such a comment and is red when one differs. A
  comment that adds a line before code still changes a binary: panic
  locations and log call sites carry line numbers.
- One recipe for what ships: `[profile.release]` of `Cargo.toml`, the profile
  `make ci` tests. A plain `cargo build --release` now keeps symbols and line
  tables (`x0ne-infer` 142 MB, 15.7 MB once stripped by
  `ci/strip-release.sh`). `ci/release-env.sh`, run first by `ci/inside-deb.sh`,
  `ci/inside-deb-lab.sh` and `scripts/sbom.sh`, refuses with exit 2 an
  environment that sets `CARGO_PROFILE_*`, `RUSTFLAGS` or a
  `CARGO_*RUSTFLAGS` variable, which would build other bytes than those
  tested. `ci/release-refusal.sh` requires a shipped `x0ne-infer`, run with
  no argument, to refuse the built-in TEST measurements as a release build
  (exit 87): step `release-refusal` of `make ci`, each `.deb` in `make deb`,
  the archive in the release workflow. A build with `debug_assertions` fails
  it (measured on 2026-10-25). `docs/ci-local.md` says which pipeline
  reproduces which binary: each embeds the path of its crates registry.
- `x0ne-engine-tlog` runs the transparency log of image references: keys,
  appends in the tlog-tiles layout, the tlog-witness request, cosignatures,
  `.tlog-proof` files, and the relay's check against a pin file (docs/cloud.md,
  "Running the log"). `scripts/pin-transparency-log.sh` pins a log after the
  archive key. `scripts/pin-archive-key.sh` adds an Unreleased entry instead
  of rewriting a released one, and refuses a REHEARSAL key unless
  `ALLOW_REHEARSAL_KEY=1`.
- `x0ne-infer/scripts/gcp-cvm.sh`: `run` and `console` pin the registers
  `X0NE_INFER_EXPECT` names (`--expect-measurement`) and refuse with 2,
  before ssh, when it is empty or malformed. On the Ubuntu VM of this recipe
  a release `x0ne-infer` with nothing pinned exits 87, and `run` used to
  wait two minutes and report 65. `run` now exits with the server's own code
  as soon as it stops. A new phase, `measure`, prints the VM's RTMR1 and
  RTMR2 from a fresh quote: trust on first use, for this development recipe
  only; `x0ne-engine cloud up` keeps pinning a signed release reference.
  `X0NE_INFER_PORT` sets the port; the source tarball is a `mktemp` file
  under `TMPDIR`, removed once copied. `tests/gcp_cvm_recipe.rs` plays every
  phase against a fake `gcloud` (measured on 2026-10-24).
- `make ci` builds the client as docs/cloud.md says (`x0ne-engine`,
  `x0ne-engine-proxy`, `x0ne-engine-cloud`, release) and runs
  `x0ne-engine cloud --help`: step `build-cloud`, after `test-release` in
  its lane; the GitHub workflow runs the same two lines. No CI built it
  before. docs/ci-local.md names the four lanes.
- `x0ne-engine-proxy pins` prints the archive key and the transparency log
  its build pins, or the refusal a session of that build gets, 99 or 100.
  `x0ne-engine cloud up` asks it first and ends with 95 there, before the
  token, the preflight, the quote and "yes"; it used to learn it after
  "yes" (nothing was created either way). The status lines of the README,
  docs/cloud.md and docs/attested-channel.md name the missing transparency
  log as well as the missing key, and `scripts/pin-archive-key.sh` keeps the
  log there when it pins the key.
- THREAT_MODEL.md lists the published attacks on this platform, read on
  2026-10-22: TEE.fail, DDRop, TDXRay, TDXdown and StumbleStepping, Battering
  RAM, WireTap, BadRAM, Heracles, RMPocalypse, StackWarp, EntrySign,
  BadFuse on EPYC Milan, Google's review of TDX Module 1.5, INTEL-SA-01436,
  GCP-2026-053, the GPU-CC analysis of arXiv 2507.02770, the H100's
  unencrypted HBM, Spill the Beans, NVBleed and GPUHammer. Each row gives its
  source, what it breaks, whether this engine is exposed, and a status; none
  is countered here. `tests/known_attacks.rs` holds the table to that form.
  The platforms this version does not run on, GCP's `g4-standard-48` (AMD
  SEV, not SEV-SNP) and Azure, are named with the reason. Three rows cover
  serving features this engine does not have, with the change that would
  expose it: a shared KV or prefix cache (PromptPeek, Gu et al.,
  CVE-2026-105752), speculative decoding (Wei et al.) and a mixture of
  experts in a shared batch (Yona et al.). The binding v3 row cites what an
  IETF draft on attested TLS says of binders inside the handshake and of
  attestation after it, and that no one outside this project has analysed
  binding v3; the availability item names the dependency on NVIDIA's NRAS
  service.
- THREAT_MODEL.md lists sixteen promises this project does not make, with
  the reason for each. `tests/public_claims.rs` reads every Markdown file,
  this section of the changelog, CITATION.cff, the package descriptions and
  the served pages, and fails on a fixed list of phrases for each promise
  (other wordings are not caught) unless the occurrence is listed with the
  reason it is not that promise (`tests/public_claims/allowed.tsv`).
- docs/cloud.md says what "not end-to-end confidential" covers, place by
  place: where the text is in plaintext and who can read it there.
- README: three crates, not two. CUDA inference in the TD ran on the H100
  on 2026-10-17 and 2026-10-18: docs/hardware-runs.md gives the account of
  both runs, and the event log and the TD report of each are in
  `x0ne-infer/tests/ccel/`; the README said no run recorded it.
  `qwen3:32b`, 17 shards, was served on 2026-10-18; the README said no
  sharded model had been. The H100 timings are this engine alone, not a
  comparison with vLLM. AMD SEV-SNP is not built in this version, and work
  on it has started; the README said it was not planned.

- `make ci`: the verdict carries the age of the RustSec database the `deny`
  step judged against (`advisory_db_age_s`). A fetch that fails, in a
  container without network or on a bad day, used to leave the old copy
  without a word and `deny` then said "advisories ok" against it; the run
  still goes on, and now says so with that age. `make ci-refresh`, which
  fetches whatever the age, says a failed fetch too.

- The serving loader (`shards::map_dir`) is held to safetensors by a test: a
  directory of pickle checkpoints (`pytorch_model.bin`, `.pth`, `.pkl`) is
  refused naming `model.safetensors`, not them, and a pickle beside the
  weights is never opened. `pull` refused such files already; this covers a
  directory that did not come through it.

- SECURITY: the TDX verifiers judge every TD attribute bit, not DEBUG alone
  (Intel TDX Module ABI 348551-008, table 3.23). A quote whose TDATTRIBUTES
  carry a debug or profiling bit (HGS_PLUS_PROF, PERF_PROF, PMT_PROF, any of
  15:0), MIGRATABLE, or a reserved bit Intel says must be 0 (26:23, 55:32,
  61:56) is refused, each bit by name: by the TD's own gate before it serves
  (65), by the relay before any key (65), by the server and the SSH client,
  signed or structural. SEPT_VE_DISABLE, the SEC bits Intel marks positive
  (ICSSD, SERVTD_EXT, 22:18, LASS, PKS, bit 31) and the two defined OTHER
  bits (TPA, PERFMON) are accepted. GCE set SEPT_VE_DISABLE alone on
  2026-10-17 and 10-18. A reserved bit a later TDX module defines is refused
  until a release accepts it.
  Before, a host could launch the image profiled or migratable and the TD,
  the relay and every client verified it.

- SECURITY: a signed image reference is refused (89) when its
  `image.version` is below `reference::MIN_IMAGE_VERSION` (0.1), or is not a
  dotted version. Raising the floor in a release retires every older image:
  a reference for an image withdrawn for a flaw, signed before the
  withdrawal, can no longer be handed back to a newer relay. Nothing is
  retired yet; 0.2 and 0.2.3 are the images measured on GCE.

- The files that hold the text of an answer (`stream.rs`, `sse.rs`,
  `local_api.rs`) say so in their header and carry no log macro, `tracing`,
  standard output macro or raw `io::stdout()`/`io::stderr()` handle;
  `tests/no_log_on_answer_paths.rs` holds each file to its header and the
  list of files to those paths.

- SECURITY: `x0ne-infer` exits 73 first thing in `main` when `LD_PRELOAD`,
  `LD_AUDIT` or `GLIBC_TUNABLES` is in its environment, whatever the value,
  naming the variable: through the first two the dynamic loader brings a
  shared object the image never measured into the process; the third sets
  glibc's behaviour from outside the image and is parsed by the loader
  before `main` (CVE-2023-4911). The binary is dynamically linked (glibc,
  libstdc++), and its unit sets no environment file, so this holds a
  launcher's mistake, not an attacker who already writes the image. An
  object already preloaded has run its constructors by then, and the
  tunables are in effect: the refusal stops the process from serving, it
  does not undo either.
  `LD_LIBRARY_PATH` was not refused: cargo sets it for every test (a
  release build refuses it since 2026-11-04, above).

- SECURITY: the relay takes an image reference only with a C2SP
  `tlog-proof@v1` next to it (`<reference>.tlog-proof`), showing the
  reference's own bytes in the transparency log pinned in the build: a
  checkpoint signed by the log, cosigned by a quorum of pinned witnesses
  within a maximum age (else the log's current checkpoint, read from its
  tiles and shown consistent), and consistent with the last checkpoint that
  machine verified. Otherwise it exits 100 before parsing the file; `up`
  ends with 95. A fork keeps both signed heads as evidence. This tree pins no
  log (`transparency::RELEASE` is `None`), so a release relay refuses every
  reference; debug test builds pin a TEST log. The formats are checked
  against Go's (golang.org/x/mod `sumdb`, transparency-dev `formats` and
  `merkle`) on a 600-entry log made by Go, and against a 300-entry log
  written by Tessera v1.0.4, the log library of Rekor v2. A pinned log is
  read at its `https://` location (`HttpTiles`: one GET per file, no
  redirect, 20 s, capped bodies, plain `http://` to the loopback alone);
  a local instance serving the TEST log and the Tessera log refreshes a
  stale proof, and an unreachable, hanging, redirecting, incomplete or
  forked log is refused (`tests/tlog_http.rs`).
- `make repro-compare A=<dir> B=<dir>` (`ci/repro-compare.sh`): the outputs
  of two builds of one commit, from two environments, byte for byte, with a
  JSON report carrying each environment (`ci/build-env.sh`). Exit 1 on a
  difference or a file in one tree only, 2 when there is nothing to compare
  (empty tree, the same tree twice, a symbolic link). Measured on
  2026-10-22 between the host and a VM on it with another kernel, OS
  release, user, locale and time zone, with the build images loaded from the
  host and again with them rebuilt in the VM: the three packages of one
  commit and the x0ne-cvm 0.2.3 image were identical; same machine and
  operator, so not yet an independent rebuild.
- SECURITY: the TCB policy options are honoured or refused, never taken and
  ignored. `x0ne-engine cloud quote`, `down`, `sweep` and `image import`,
  which start no relay, refuse `--min-tcb-evaluation` and
  `--max-collateral-age` (exit 2); they used to accept them without effect.
  The relay's `config` event names the policy its verdicts will apply
  (`tcb_policy`), and `up` and `run` refuse a relay that names none, or one
  looser than the options or the build's floor (95, nothing created). Tested
  on the relay binary (its config with and without the flags) and on a fake
  relay that takes the flags and keeps the floor.
- SECURITY: a TDX module version Intel's tcbInfo publishes no identity for,
  or whose ISVSVN is below every level Intel publishes for it, is a verdict
  against the platform (`TcbRejected::ModuleUnknown`,
  `ModuleBelowEveryLevel`), as a platform TCB below every level already was.
  While serving it loses the standing at the next hourly check; it used to
  read as unusable collateral, which leaves the standing to age out over 24
  hours. At start-up it was and stays a refusal (76). The live check is also
  given the instant the standing is dated by, read before the fetch: a slow
  fetch no longer dates a renewal later than the time its collateral was
  judged against.
- SECURITY: the live verdict is re-read while serving (`tcb_standing`): every
  hour the TD, in cloud mode and outside it, fetches the tcbInfo, the QE
  identity, the PCK CRL and the root CA CRL again and judges them against
  the quote it was admitted on, under the same `TcbPolicy`. A verdict against
  the platform (a status Intel does not accept, no matching level, a revoked
  PCK or PCK CA, an evaluation below the floor, a QE identity that does not
  match) loses the platform's standing for good: the next question is a 503
  naming it, before the model runs, until a restart re-attests. Collateral
  not fetched or not readable leaves the last verdict standing for at most
  the policy's collateral age limit (24 hours), then the answers stop too.
  Until now the collateral was fetched once at start-up and
  `tcb::LIVE_LIMITATIONS` said so. Tested on a fake PCS that rates the
  platform OutOfDate after boot (TD and relay: 503, the model does not run,
  a later UpToDate restores nothing) and on one that stops answering (the
  answers go on until the age limit).
- SECURITY: Intel's root CA CRL is read (`tcb::verify_root_crl`), by the TD
  before it serves and by the relay at each verdict, from the root
  certificate's own CRL distribution point
  (`certificates.trustedservices.intel.com/IntelSGXRootCA.der`;
  `x0ne-infer --root-crl-url` overrides it). The PCK CA that issued the TD's
  PCK, or Intel's TCB signing certificate, listed on it is a revocation (65);
  a root CRL missing, outside its window, not signed by the pinned root or
  carrying a critical extension is unusable (76). Intel issues it for a year
  (number 1, 2026-02-26 to 2027-02-26, empty, read 2026-10-23), so it is
  judged by its own window and not by the 24-hour collateral age limit. The
  verdict's CPU line and the limitations say so. Tested on synthetic CRLs
  (PCK CA listed, TCB signer listed, a leaf's serial listed, expired, signed
  by the PCK CA, missing: TD and relay, no key sent) and on Intel's CRL of
  2026-10-23 with the GCE quote of 2026-10-18.
- SECURITY: a TCB floor under Intel's verdict (`tcb::TcbPolicy`), in the TD
  before it serves and in the relay at each verdict. The tcbInfo and the QE
  identity are fetched with `update=early` and refused below TCB evaluation
  22, Intel's TCB recovery of 2026-08-11 (INTEL-SA-01436, TDX module 1.5.28
  and earlier); the tcbInfo, the QE identity and the PCK CRL are refused when
  issued more than 24 hours before the verdict, even inside their 30-day
  window (exit 76). Until now PCS's default `standard` answer was taken: on
  2026-10-22 it was evaluation 20 and rated TDX module ISVSVN 11 UpToDate,
  which evaluation 22 rates OutOfDate. A stricter floor can be built with
  `TcbPolicy::tightened`; a looser one cannot. A host Intel does not rate
  UpToDate or SWHardeningNeeded under evaluation 22 is now refused. Tested on
  synthetic collateral and on Intel's collateral of 2026-10-22 with the GCE
  quote of 2026-10-18, which passes. The relay takes
  `--min-tcb-evaluation N` and `--max-collateral-age secs`, stricter than the
  build or a usage error (2), and its verdict's CPU line names the floor it
  applied; `x0ne-engine cloud up` and `run` take the same options and pass
  them to it, a looser value refused before any quote (exit 2).
- SECURITY: an answer's length is padded for the VM's host, without an
  option to turn it off. A whole answer's JSON body ends in spaces up to a
  Padme size (PURBs, Nikitin et al., PETS 2019) of at least 16 KiB, and the
  answer leaves the TD once a Padme number of 100 ms ticks has passed since
  its turn began, at least 10, so never within one second. An error or a
  refusal of a whole answer leaves the same way, `{"error": ...}` padded,
  its head of one length whatever the status (an `x0ne-pad` header): it
  used to leave as a short text body, a refusal at once. A chat, whole or
  streamed, runs in the model's turn, which ends at that same size of ticks
  after it began, counted when the generation ends, and holds the answer's
  queue place until then: an answer asked while another runs starts then,
  and a full queue's 503s stop then, not when the model frees up, which
  told how long the other ran to the token. A stream's number of frames,
  the last included, is rounded up the same way, at least 10 frames, the
  last frame waiting for it after the text has passed on; an error frame
  too. Both stop at 8704 ticks (870.4 s), the last size within the 15
  minutes a relay waits: a stream whose text is not out by then ends in
  error there, and a whole answer that ran longer leaves when done, its
  time rounded to a tick. Padme adds at most 11.6 % (15 on 129) and leaves
  300 sizes up to 2^20. Measured on the loopback between the relay and a
  simulated TD (2026-10-23): whole answers of 1 byte to 8 KiB of content,
  seven record traces before, leave as one trace of 16581 bytes at 1.00 s
  (2026-10-24); streams of 1 to 16 steps, three traces before, as one of nine
  frames and the final pair at 0.92 s; a 9 s stream ends 0.5 s later and
  costs 4 % more bytes. The host still reads the length to within a size,
  the frame cadence, when a stream starts and ends, and the request's size.
  Whole answers used to leave as soon as done, at their own size; streams
  ended on their last token. With `--max-queue 0`, a request sent as a
  stream ends may get a 503 until that stream's turn ends.
- SECURITY: the overall NRAS token must name each per-GPU token it covers.
  Its `submods` claim holds, for each GPU, `["DIGEST", ["SHA-256", hex]]`
  over that GPU's token as sent; the verifier now requires one entry per
  per-GPU token, under its name, with that digest, and no other entry.
  NVIDIA's NVAT checks the digests and their number but not the label; the
  verifier reads NRAS's `SHA-256` and NVAT's own spelling `SHA256` and
  refuses any other. A per-GPU token from another NRAS answer for the same
  nonce and GPU, an overall token without `submods`, naming a GPU more or
  another GPU, or holding anything but a SHA-256 digest, is refused (75).
  The shape and the digest were read from the production token of the
  2026-10-17 run. Applies to the boot document and to each connection.

- SECURITY: a local GPU certificate serial named twice is refused (75): the
  sorted comparison of token `ueid`s with local serials let one GPU's token
  stand for two GPUs when a serial repeated. The NRAS issuer is now compared
  as the origin `https://nras.attestation.nvidia.com`, or a path under it;
  a prefix test let a longer host such as
  `https://nras.attestation.nvidia.com.example.net` pass.

- SECURITY: with the GPU product (`--attest cpu+gpu`), every TLS connection
  to the TD now carries GPU evidence of its own. `GET
  /v2/attestation/session` (schema `x0ne-infer/session-attestation/v4`)
  returns, after the connection's quote, NRAS tokens for the nonce
  `SHA-256("x0ne-infer/v4/gpu" ‖ exporter ‖ SHA-512(signed TD report))`:
  the connection's TLS exporter and the header and body of that same quote.
  The relay verifies them like the document's (pinned NVIDIA intermediates,
  per-GPU policy, `ueid`) and requires the GPUs the document attested; a
  connection whose tokens answer another nonce (an earlier connection, a TD
  on another machine, the boot document) or name another GPU is refused
  (75) and stops the session, and a session quote without its GPU section
  is refused. Until now the GPU tokens were taken once per boot, for a
  nonce anyone could compute from the document. The binding is made by the
  TD's software: Hopper's GPU report names no VM, and the link falls with
  the CPU TEE (TEE.fail). The session schema v3 is refused, so a relay and
  a TD of different versions do not agree. Each new connection now costs one
  NVML collection and one NRAS round trip (not measured on hardware).

- `x0ne-sdk`, a prototype, not served by the TD binary: the caller checks a
  TD's Oblivious HTTP key itself (TDX quote to the pinned Intel root, live TCB
  and PCK CRL from relayed collateral, MRTD and RTMR1..3 pins, `report_data`
  binding the key, this caller's nonce and the receipt key), then seals its
  chat request to that key (RFC 9458 over RFC 9180, Binary HTTP padded to
  4 KiB..4 MiB buckets) and checks the answer's receipt under the key the quote
  bound. The verifier is x0ne-infer's own `pcs.rs` and `tcb.rs`. Builds for
  `wasm32-unknown-unknown` with a C ABI and no imports; `make sdk-wasm` runs it
  in Node against the simulated TD. `docs/sdk-e2e.md` says what it does not
  do; the product claim does not move.
- SECURITY: an image reference may pin RTMR0 to Google's endorsed firmware,
  `rtmr0.policy: "gce-endorsed"`. The client then fetches the firmware
  binary Google's signed endorsement names from Google's bucket, checks its
  SHA-384 is the signed one, computes the MRTD the binary measures (TDVF
  metadata, as google/gce-tcb-verifier does) and requires the quote's; every
  RTMR0 event must then be the reference's for the machine type, the
  firmware's configuration volume being the binary's (`"firmware:cfv"`).
  A binary other than the signed one, an MRTD the binary does not measure,
  a changed ACPI table, TD HOB, Secure Boot or boot variable, an event
  missing, added or moved refuse (65); a bucket that cannot be read refuses
  with 76. Google's binary `53c558fe…` measures MRTD `c1ee9c16…`, the
  quoted MRTD of the GCE boots of 2026-10-17 and -18, and its configuration
  volume is the RTMR0 event of their logs (measured 2026-10-22). `report`
  is unchanged and is still the policy of every published reference; a
  client without this change refuses a `gce-endorsed` reference (unknown
  field `events_sha384`). `gce_firmware` (example)
  prints a binary's MRTD and the RTMR0 list of a boot. README "RTMR0 and
  Google's firmware" says what this removes from the trust in Google and
  what remains.
- SECURITY: an image reference may set `mrtd.min_svn`, a floor on the TDX
  SVN of the Google endorsement that names the quoted MRTD: an older
  firmware Google once endorsed is refused (65), under `report` and
  `gce-endorsed` alike. Absent or 0, no floor; published references carry
  none.
- Cloud mode serves a model owner's sealed weights, the key staying on the
  owner's machine (`docs/model-key.md`). `x0ne-engine-proxy --model-key
  <file> --key-policy <file>`: after the verdict and the owner's policy
  (images by MRTD/RTMR1/RTMR2, TCB, GPU, model, sealed file, expiry; exit
  102 if not), the relay draws a nonce, the TD quotes an X25519 key born at
  its boot over that nonce and the session binding (`GET
  /v2/model-key/recipient`), and the key goes to it wrapped by HPKE (RFC
  9180, X25519, HKDF-SHA256, AES-256-GCM) with a grant naming the sealed
  file, the served digest and the expiry (`POST /v2/model-key`). The TD
  (`--sealed-weights`) checks the sealed file against the config before any
  evidence, opens only a nonce it issued, once, drops its key pair after one
  key or three failures, re-takes the release decision, unseals, enforces the
  served digest and stops serving once its own clock passes the grant's
  expiry. That clock is the host's: a TD clock held back serves as much
  longer, within 24 h of running time from the release, and the relay never
  compares it with its own (a test keeps this behaviour). Refused, each by
  a test against the simulated TD: an image the policy does not name, an
  expired policy, a replayed recipient quote, a recipient key the quote does
  not name, a wrapped key posted to another TD, a release nonce posted twice,
  a tampered sealed file, other weights under the same key. `x0ne-engine
  cloud up|run --model-key <file> --key-policy <file>` passes both to the
  relay (both or neither, files only, a key typed in their place refused
  unprinted); the policy's `sealed_source` (URL and size, https or loopback
  http, no userinfo) travels in the session config, so in the quote, and the
  TD fetches the file after its attestation with the catalog's transfer code,
  pinned by the config's size and SHA-256, before its TLS server opens (77
  for other bytes or a file that is not an envelope, nothing kept; 96 a source
  it may not use, or a failed transfer, whose partial of the source's bytes
  stays for the next attempt). An https source on a literal loopback,
  link-local, private or unspecified address, or on `localhost` or a cloud
  metadata name, is refused; names are not resolved. No message prints a
  source URL's userinfo. `up` refuses a
  relay config that names sealed weights without a model key, none with one,
  or no source, before anything is created. `x0ne-infer seal` prints the
  sealed size the policy needs. Never run on TDX hardware; the sealed file is
  hosted by the owner, not uploaded by `x0ne-engine`; TDX only.
- AMD SEV-SNP verifier (`x0ne-infer::snp`, `verify::cryptographic_snp`,
  `remote_verify::verify_snp_evidence`, `SnpSessionCheck`), not wired to any
  host, guest image or relay. A report (versions 2, 3 and 5) must chain
  through its VCEK to an ARK and ASK pinned in the code (Milan, Genoa,
  Turin, as AMD's KDS serves them), describe that VCEK's chip and TCB, come
  from VMPL 0 with no DEBUG and no migration agent, and carry every TCB at
  or above a minimum (default per CPU line from AMD-SB-3020 and
  AMD-SB-3027; the BadRAM alias check on Milan and Genoa). Milan is refused
  unless allowed. `REPORT_DATA` is the TDX binding; the client requires a
  pinned launch digest (89). No new dependency. The TDX path is unchanged.
  README and THREAT_MODEL say what it proves and what it does not.
- `x0ne-engine cloud up` and `run` with a token they cannot renew (`--auth
  paste`, `stdin`) end the session 5 min before the token expires, so that
  the VM is deleted while the token is still valid. `--max-run` is cut to
  fit: a token with 59 min left and the default 60 min give 54 min, and the
  quote, `--max-cost` and the VM's `maxRunDuration` count 54. The cut, the
  token's expiry and the reason are printed before the quote, at `[5/5]`, at
  the end and in `status`; the token is not. A token that leaves less than the
  boot timeout plus 5 min of serving is refused before anything else is read
  (exit 91), and again after "yes" when the wait at the prompt used it up;
  so is a token whose expiry Google's tokeninfo does not give. They used to
  start, with a warning that Ctrl-C could not delete the VM once the token
  had expired. 5 min is about four times a `down` measured once: about 69 s
  to delete the VM and 4 s its firewall rule. `--auth gcloud`, which renews
  the token, is not cut. With any token, `serving` is no longer waited for
  past the end of the session (exit 93).
- SECURITY: `x0ne-infer` overwrites the value of `X0NE_INFER_KEY_HEX` with
  zeros in the environment block set at exec, before it removes the
  variable: `/proc/<pid>/environ`, which the same user and root can read,
  no longer shows the key for the life of the process. It still does from
  exec to the first step of `main`, and the launcher's environment keeps it.
- OpenAI API: `temperature` (0 to 2) and `top_p` (0 to 1) sample, through
  candle's `LogitsProcessor`, one per request; `seed` repeats a draw, and the
  server draws one from `/dev/urandom` when absent. 0 or no `temperature` stays
  greedy, and there a `top_p` below 1 or a `seed` is a 400 that names it rather
  than a parameter ignored. `max_completion_tokens` is read as `max_tokens` (two
  different values: 400). `stop` (a string or up to 4, each at most 256 bytes)
  ends the generation loop and the answer before the first one met,
  `finish_reason: "stop"`; the receipt commits to the text returned. All four
  were a 400 before. Tool calling (`tools`,
  `tool_choice`, `functions`, `function_call`, `parallel_tool_calls`, a `tool`
  message, `tool_calls`) is a 400 saying it is not supported yet; the relay
  applies the server's rule instead of its own. Both servers, and the relay,
  which forwards the fields.
- Streaming: `stream: true` on `x0ne-infer` (TD and plaintext) answers
  OpenAI's `chat.completion.chunk` events as the model generates: the role,
  the content deltas, a final chunk with `finish_reason`, the usage chunk
  (`choices: []`) when `stream_options.include_usage` is true, then
  `data: [DONE]`. The `x0ne` block (receipt, opening, signed payload) rides
  the final chunk only; the receipt commits to the concatenated deltas, and
  nothing is signed for a stream its client left. A stop sequence split
  across tokens is never streamed, and no delta splits a UTF-8 character.
  Refusals before the first token (400, 413, 503) stay HTTP statuses. The
  text is shown before the receipt: a failure after the 200 is one error
  event with a fixed message (`"code": "generation_failed"`), then the
  body's end, as after a success; never a final chunk nor `[DONE]`.
  Backends stream through `LoadedModel::generate_streaming` and a
  `TokenSink`.
- Stream padding, not optional: one frame every 100 ms, all of one size per
  stream (512 to 768 bytes, set by the echoed `model`) whatever the text, an
  SSE comment when there is none, and a last frame of 16 KiB, success or
  error. Text is padded in `obfuscation`; `stream_options.include_obfuscation`
  is a 400 that names it. With `stream: true`, `model` is at most 256 bytes
  once JSON-escaped (400). No event from the generation for 90 s ends the
  stream in error.
- Tests: the TLS records a simulated TD writes to the relay, read off the
  TCP link between them: past the HTTP header, a record per frame, all of
  one size, for short, mixed and burst streams; the last frame a full
  record and a short one with an `x0ne` block of 7322 bytes; an error the
  same two records, the chunked end included, then its connection still
  open 1.5 s after the body's end and taken by the next stream, no new one
  opened. Two `#[ignore]`
  measurements: `measure_stream_records_on_the_wire` (sizes, and the gaps
  before frames with and without text, the TD on its own runtime) and
  `measure_stop_under_load_of_concurrent_and_slow_streams`.
- A stream holds its `--max-queue` place until its generation ends, not
  until its header; a client that hangs up stops the generation at its next
  step and frees the place. A body still written to a slow reader holds one
  of `--max-queue` + 2 open stream places until it ends: one stream more is a
  503 with `Retry-After` before anything runs; whole answers are not counted.
- `stream` takes a bool or `null`, `stream_options` an object or `null`;
  `stream_options` without `stream: true` is a 400. `x0ne-infer-lab` refuses
  `stream: true` with a 400 rather than ignoring it. `/v2/ready` says
  `"streaming": true`.
- Relay streaming: the local endpoint streams `stream: true` from a TD whose
  `/v2/ready` says `"streaming": true`, and emulates it from a whole answer
  otherwise (`x0ne.stream_emulated: true`). Every TD event is checked against
  a whitelist and rebuilt, never copied; the padding stops at the relay. The
  text passes on as it comes. The final chunk, the usage chunk (always asked
  of the TD, passed on when the client asked) and `[DONE]` go out together,
  once the receipt verifies over the streamed text, the usage equals the
  receipt's and the TD's body ended clean after `[DONE]`. `x0ne`, with
  `receipt_verified` and `session`, rides the final chunk only; with
  `include_usage` the other chunks carry `usage: null`. Otherwise one error
  event (`"type": "x0ne_engine"`, a fixed message) takes their place, then
  the body ends as a whole one does, and its `code` says what follows:
  `receipt_verification_failed` and `stream_protocol` stop the session
  (exit 65, after the event); `stream_cut` loses it (a cut body, 30 s
  without a byte read, 120 s without an event read, 15 min in all, a local
  client that leaves a stream without a byte read for over 1 s);
  `generation_failed` keeps it, and the TD's connection too when the TD's
  body ends within 1 s of the event: the relay reads that end, waiting 1 s
  at most, before it passes the event on; `session_stopped` ends
  every stream of a session that stops, and new requests are a 503; a whole
  answer that comes back after the stop is a 503 `session_stopped` too. A
  local client that reads nothing for 30 s is dropped and its TD connection
  closed; stopping the endpoint waits at most 5 s for open connections.
- Changed for clients of the relay's streams: `x0ne` now rides the final
  chunk only, where the emulation, the relay's only stream before, repeats
  it on every chunk (it still does for a TD without streaming). Read it from
  the chunk with `finish_reason`.
- The relay's 502 for a whole answer whose receipt fails carries
  `"code": "receipt_verification_failed"`, the code of the stream's event;
  a 200 that is not `text/event-stream` to a stream, `"stream_protocol"`.
- `x0ne-engine-proxy chat`, and so `x0ne-engine cloud run` and `chat`,
  stream when standard output is a terminal: the text shows as it comes,
  the receipt line only after the final chunk, `[DONE]` and the clean end
  of the body. Redirected, it asks for whole answers, verified before they
  are written. A failed receipt, a stream cut before its receipt or a
  session stopping prints a red line under the text saying it is not
  verified, and ends the chat. A cut exits 1 (`run`: 96). A failed receipt,
  a broken protocol or a stopping session exits 3, and `run` then waits up
  to 10 s for the relay's refusal and exits with its code, 65 (96 without
  it). A whole answer's coded 502 ends it too.
- `finish_reason` is `"length"` when the context window cut the answer below
  the `max_tokens` asked for; it read `"stop"`, as if the model had ended it.
  Whole and streamed answers, and `x0ne-infer-lab`.
- Relay: when the TD's quote limits turn a new connection away (429, or 503
  `busy`), the local request is a 503 with `Retry-After: 1` and the session
  goes on. It was a 502 that lost the session: eight local requests at once
  against a TD at `--max-queue 2` lost it (2026-10-22). The relay opens one
  connection per local request in flight when none is free, so a burst can
  meet the quote gate, whose entry below says the honest relay never does. A
  failed quote (503 `session quote unavailable`) still loses the session.
- Relay: the TD's 503 for a full queue keeps the TD's `Retry-After` (5 s),
  capped at 120 s. The relay dropped it, and openai-python fell back to its
  own backoff, about 0.5 s then 1 s. Every other 5xx of the relay (a failed
  generation, a lost or stopped session) carries `x-should-retry: false`,
  which openai-python reads before the status: it sent a whole answer whose
  generation failed twice more, three generations for one request
  (openai-python 3.36.0 and 1.109.1, 2026-10-22). A 503 with `Retry-After`
  carries no such header and is retried after the delay it gives.
- CI: the defaults name no host's layout. `CI_CACHE` defaults to
  `${XDG_CACHE_HOME:-~/.cache}/x0ne-engine-ci`, with the staging, the sccache
  disk cache and the build lock under it; containers join a cgroup only when
  `CI_CGROUP_PARENT` names one; `make deb` needs `X0NE_OS`, and the
  post-merge hook covers `main` unless `x0ne.ci.branches` says otherwise. A
  host's own settings go in `~/.config/x0ne-engine/ci.env` (`KEY=value`,
  read, not run; the environment wins). No desktop notification any more:
  `CI_NOTIFY_CMD`, when set, is run after each verdict.
- CI: `make ci` waits for the build lock alone, at most `CI_WAIT_MAX` s,
  and records the wait (`lock_wait_s`); a `cargo` that holds no lock no
  longer stalls it. The lock is `CI_LOCK` (default `$CI_CACHE/build.lock`),
  the same from any clone.
- CI: every run copies its tree into `$CI_CACHE/v2/src`, rewriting only the
  files whose content differs, and builds it in `$CI_CACHE/v2/target`. An
  unchanged tree rebuilds nothing, and two worktrees at one commit get one
  verdict: on the shared target, a tree older than the last build ran that
  build's binaries. `CI_WORKTREE=1` writes `<sha>+dirty.json` when
  the tree under test is not the commit's, changes git status does not show
  included (a file marked `--skip-worktree`). Dev and test profiles build with `line-tables-only`
  debug info (`CI_DEBUGINFO`); `v2/target` is emptied past
  `CI_TARGET_MAX_GB` (40).
- SECURITY: the TD's PCK certificate is checked against Intel's PCK CRL
  (PCS v4 `pckcrl`, for the CA that issued the PCK), fetched live by the TD
  at start-up and by the client at each verdict. A listed PCK refuses (65);
  a CRL that is missing, outside its thisUpdate to nextUpdate window, not
  signed by the PCK's issuer or carrying a critical extension refuses (76);
  `x0ne-infer` outside cloud mode exits 76 for both, with the rest of the
  live collateral. Intel's root CA CRL is not read. Intel's platform CRL of 2026-10-18 is
  vendored (`x0ne-infer/tests/pcs_live/`): it lists 57 PCKs, not the one of
  that day's run.
- SECURITY: no command line prints an argument it does not know: a `--flag`
  is named without its `=value`, anything else is not printed. Nor a value it
  refuses: the flag is named, the value is not (a model name, `--auth`,
  `--project`, `--listen`, `--max-tokens`, `--device`...), and a path that
  holds a run of 32 or more hex digits is not printed either. `x0ne-infer`
  refuses with exit 2, before anything is collected, an unknown argument, a
  `--flag=value`, a flag without its value, a malformed or zero
  `--max-completion-tokens` or `--max-handshakes`, a malformed `--max-queue`
  and an invalid `--allow-host`. It used to print "ignored", or nothing, and
  start: `--expected-model-digest=<hex>` served with no pin on the weights,
  `--max-queue 8o` with the default. `--help` is read anywhere on its line.
  `chat --key-file` followed by 64 hex digits, the key itself, is refused
  (relay and `x0ne-engine cloud chat`).
- SECURITY: each per-GPU NRAS token must report its three certificate
  chains (attestation report, driver RIM, VBIOS RIM) `valid` with OCSP
  `good`, OCSP nonce matched and response valid, and no
  `x-nvidia-mismatch-opaque-data-records`, as NVAT's default policy; and,
  beyond it, `secboot` true and `dbgstat` "disabled". The per-GPU
  tokens of the 2026-10-17 and 2026-10-18 runs pass
  (`x0ne-infer/tests/nras_live/`).
- The `ueid` limitation names the cloud runs where production NRAS tokens
  matched it (2026-10-14, 2026-10-17, 2026-10-18) instead of saying it was
  never exercised.
- Documentation brought back to the code in README.md, SECURITY.md and
  THREAT_MODEL.md. The TD's key lease runs 24 h from the release at most; the
  TD does not read the session expiry, the relay does. Beside `memfd_secret`,
  the released key has ordinary copies (the TD's parsed array, the loader's
  `ReleasedKey`), and the receipt signing key is ordinary heap. PCS statuses
  `UpToDate` and `SWHardeningNeeded` are both accepted. Google's pinned root
  is not checked against its validity window. Of revocations, Intel's root
  CA CRL and the NRAS chain's own OCSP are not read. CI runs `cargo deny`,
  not `cargo audit`, and `deny.toml` ignores `paste`. Cloud mode's attested
  channel and key release, and the release workflow, are no longer called
  unbuilt; the 0.2.0-beta.7 measurements file names its registers.
  `tests/doc_claims_follow_code.rs` holds each statement to the code fact.
- `pull` downloads up to 4 files at once, and a file over 64 MiB in 64 MiB
  byte ranges at once, at most 16 requests in flight in all. Ranges
  written are listed in `partial/<sha256>.ranges`: an interrupted pull asks
  only for the missing ones, and a range listed past the end of the `.part`
  counts as missing. A range is retried up to 3 times; after a
  redirect, ranges go to the redirect target, one resolve per file. A source
  that ignores ranges is read in one stream. Each file is still hashed whole
  against the catalog before anything is installed. `x0ne-engine pull`
  progress is kept per file.
- 2026-10-21, decode speed: Qwen3 runs on `x0ne-infer/src/qwen3.rs`, a
  modified copy of candle-transformers 0.11.0's model (NOTICE). The KV cache
  is reserved once per request and written in place, grouped-query attention
  reads each KV head once, and the server fuses q/k/v and gate/up into one
  matmul each (the lab keeps them split). A prompt is prefilled in passes
  sized for its own length instead of the full context: never below the chunk
  at the full context, at most the larger of that chunk and 1024 tokens.
  `/v2/ready` adds `prefill_chunks`, the chunk by prompt length, fixed at
  load; the relay passes `prefill_chunk` and `prefill_chunks` in its
  `serving` event and in `/x0ne/v1/status`. Greedy answers are not
  byte-identical to the previous version's: on prompts of 3 827, 7 926 and
  16 120 tokens they part after 39 to 55 words.

- x0ne-sdk: `attest::verify_quote` runs the steps of `verify_key` from
  `quote` to `revocation` for a `report_data` the caller computed;
  `verify_key` calls it with the key binding, its refusals unchanged.
  `x0ne-sdk/tests/real_quote_2026_10_18.rs` replays the whole quote of the
  GCE run of 2026-10-18 through it, offline: accepted (UpToDate, the MRTD,
  RTMR0 and PCK digest the relay's verdict named) on Intel's collateral of
  2026-10-22 for FMSPC `00806f050000` at a clock of that day; refused at
  `binding` by `verify_key`, its `report_data` being the relay's binding
  v2; refused at the step named for one bit of any signature or of the
  signed TD report, other pins, another `report_data`, collateral of
  another platform, stale, of evaluation 20 or cut, a stale or foreign PCK
  CRL, and a cut PCK chain. The TCB info and QE identity of the run's day
  were not kept: the collateral is four days later. `Collateral`'s doc
  names the GETs with `update=early`, as the relay makes them: PCS's
  default answers evaluation 20, which the floor of 22 refuses.

- x0ne-sdk verifies a TD as the relay does, with the relay's files compiled
  in by `#[path]` (`gce_endorsement.rs`, `ccel.rs`, `reference.rs`,
  `tdvf.rs`, as `pcs.rs` and `tcb.rs` already were). The MRTD must be in
  Google's launch endorsement, signed under the Google root the reference
  names, for the caller's machine type, instead of equal to a pin; RTMR0..3
  are the replay of the TD's event log (`KeyDocument.ccel_b64`), every
  RTMR1 and RTMR2 event on the image reference's closed lists, RTMR3 zero,
  instead of RTMR1..3 equal to pins; Intel's root CA CRL is read after the
  PCK CRL (`revocation`); the platform (`tcb`, `revocation`) is judged
  before the image (`measurement`), the relay's order. `Policy` takes an
  image reference (`attest::parse_reference`) and a machine type, pins
  optional on top; `Collateral` carries the root CA CRL and Google's
  endorsement, `attest::ROOT_CA_CRL_URL` and `attest::gce_endorsement_url`
  name the relay's GETs. Breaking for the prototype's callers: the key
  document, the collateral and the C ABI's policy have new required fields.
  The quote of 2026-10-18 now passes with its own log, Google's endorsement
  of its MRTD and the run's reference, without pins (image x0ne-cvm 0.2.3);
  each alteration of the endorsement, of the log, of the reference's root
  or machine type, and of the root CA CRL is refused at its step, and the
  bench refuses a root CA CRL withheld, expired, foreign, altered or listing
  the PCK CA or the TCB signer. The relay's own verification is unchanged:
  those files gain `#[cfg(not(x0ne_sdk))]` on their tests, their fetches and
  the reference's loading from disk, nothing else. Left as it was: the
  caller's clock, the NRAS token, the reference's archive-key signature and
  transparency log entry, RTMR0 pinned to the endorsed firmware (refused).

On 2026-10-18, when this version's number was set:

- Version 0.2.0-beta.7 (`Cargo.toml`, `Cargo.lock`, `CITATION.cff`,
  `ci/deb`). Builds with and without the NRAS P-384 intermediate (below) both named themselves
  0.2.0-beta.6; this version tells them apart.
- `measurements/0.2.0-beta.7.json` names the RTMR1 and RTMR2 of the
  2026-10-18 GCE run of x0ne-cvm 0.2.3 (disk tar `9537364d…`, verdict
  VERIFIED), equal to what the x0ne OS predictor (`cvm/predict_measurements.py`)
  computed for that image. That run's reference was signed by the
  TEST archive key: the file says `"provenance": {"reference_signed_by":
  "test-archive-key", "release": false}` and stays TEST until the signing
  ceremony: a release build of this version refuses it (exit 87) unless
  pinned otherwise. Its log, TD report, reference, quote and signature are kept as
  fixtures (`x0ne-infer/tests/{ccel,reference,run_fixtures}`).
- SECURITY: `make run-fixtures` writes nothing unless the relay's report
  names this reference's SHA-256 (another one was a note), the quote
  verifies again to the pinned Intel root, and the release archive key
  signed the reference; `RUN_TEST_KEY=1` (`--test-key`) accepts a TEST
  signature, says so in the first note and writes `"release": false`.
- SECURITY: a measurements file may carry `provenance`; a release build
  refuses one with `"release": false` (exit 87), a debug or lab build warns
  and goes on.
- SECURITY: NRAS tokens are verified under two pinned intermediates, 004
  (RSA) and 005 (P-384), on the client and in the TD. In NVIDIA's
  production JWKS as read on 2026-10-18 at 10:03:39 UTC, 72 of the 200
  keys chained to 005 (104 of the 200 had already expired); the oldest 005
  leaf in that one snapshot dates from 2026-10-15 23:21 UTC, and 005 is
  valid from 2026-10-08. When NRAS began signing under 005 was not
  observed. The leaf was verified as RSA only, so a token signed under 005
  was refused. The pin fixes the algorithm of the leaf's signature:
  sha256WithRSAEncryption under 004, ecdsa-with-SHA384 under 005; a leaf
  declaring another, or a pin of the wrong key type, is refused. The JWT
  stays ES384 only, under a P-384 leaf key. Their root,
  CA 001, is not pinned, so nothing checks its signature on an
  intermediate: each is pinned by the SHA-256 of its whole certificate as
  well as of its SPKI, and `x5c[1]` must be that certificate byte for byte.
  A certificate made around a pinned key no longer brings its own validity
  window; one NVIDIA re-issues is refused until it is pinned. `Anchors`
  and `TdAnchors` carry `nras_intermediate_pins`;
  `NVIDIA_NRAS_GPU_INTERMEDIATE_SPKI_SHA256_HEX` is now
  `NVIDIA_NRAS_GPU_INTERMEDIATE_004_SPKI_SHA256_HEX`.

## 0.2.0-beta.6 — 2026-10-18

- Version 0.2.0-beta.6 (`Cargo.toml`, `Cargo.lock`, `CITATION.cff`,
  `ci/deb`). `measurements/0.2.0-beta.6.json` names no register: no boot
  of its image has been measured yet.
- Sharded models are served as published. `pull` keeps the shards
  and their index; nothing is merged. The engine maps each weight file
  read-only (one open, one `mmap`) and reads each tensor from the shard the
  index names (`shards::ShardedSlices`), instead of copying the weights into
  the process. An aligned tensor goes from the mapping to the GPU (candle
  0.11 `convert_slice`); in CC mode that copy still crosses memory shared
  with the host, encrypted and signed, through the driver's bounce buffers
  (NVIDIA, 2023, WP-11459-001, p. 27; docs/pull-run.md). In a TD, `qwen3:32b` (61.0 GiB, 17 shards) takes 61.0 GiB
  of the model store, a tmpfs of 117 GiB; with the merge, shards and
  merged file took 122 GiB (computed, not measured on a TD). A copy pulled
  earlier, shards merged, is replaced on the next `pull`.
- SECURITY: the shard set is checked, not trusted. The weight files come
  from the catalog entry, never from a directory listing. The index and
  the shard headers must agree exactly; a tensor in two shards, a shard the
  index does not name, one it names and is missing, and a key twice among
  a header's tensors, in one tensor's fields or in `weight_map` are refused
  (72 in cloud mode). Keys inside `__metadata__` and the index's
  `metadata` are not checked: no tensor is read through them. candle's
  `MmapedSafetensors::multi` returns the last file's copy of a duplicated
  tensor; it is not used.
- The served-model digest is version 2, one definition for every
  generative model: sha256 of `x0ne-model-digest/2\n` and the `sha256sum`
  lines of `config.json`, `tokenizer.json` and the weights (the file, or the
  index and every shard), sorted by name (`model_digest.rs`, docs/cloud.md).
  Anyone can recompute it with coreutils, it no longer depends on a merge,
  and the catalog parser refuses a pin that does not follow from the
  sha256s it lists. The engine recomputes it on the files it loads. Pins
  changed:

  | model | v1 | v2 |
  |---|---|---|
  | `qwen3:0.6b` | `a21fba48…` | `b430888f…` |
  | `olmo2:1b` | `06fe6839…` | `084ebfa7…` |
  | `qwen3:8b` | `d750e7af…` | `e1776f7c…` |
  | `qwen3:1.7b` | none | `24d5d12d…` |
  | `qwen3:14b` | none | `a59e04e0…` |
  | `qwen3:32b` | none | `745f026c…` |

  `--expected-model-digest` and every record that names a v1 value must
  take the v2 one. Sealed models (`decide`, GLiClass) keep their own pin.
- The lab looks a base's openness up by its served digest (v2), no longer
  by the sha256 of `model.safetensors`, or of the index for shards: two
  shard sets under one index had one key. `/learn/v1/model` gives
  `openness.served_digest`; the decision encoder keeps its file's sha256.
- Cloud mode serves all six catalog models. `qwen3:32b` needs a
  `--max-run` of 45 min or more (boot timeout 39.3 min plus 5).
- `/v2/ready` reports `context_tokens` and `prefill_chunk`: the model's
  context, cut to what fits in the GPU memory left once the weights are
  loaded, and the prefill chunk the TD uses. The
  relay passes the context in its `serving` event, `up` prints it at
  `[5/5]` and `/x0ne/v1/status` carries it as `model.context_tokens`.
- `x0ne-infer --model-dir` and `x0ne-infer-lab` load a directory with
  `model.safetensors` or an index and its shards; both is refused (71).
  `x0ne-infer merge-shards` remains, for tools that take one file.
- `memmap2` 0.9 becomes a direct dependency of `x0ne-infer` (it was in
  the lock through candle).
- `quote`, `up`, `run` and `image import` name the image of the reference
  the relay will take: `--reference`, else the newest installed
  `x0ne-cvm-<version>.json`, no longer `DEFAULT_IMAGE` whatever that
  version. The relay's `config` event names the image and disk of
  the reference it verified; `up` refuses another, or none, with 91 before
  anything is created. A drift used to fail at verification, on a VM
  already paid for. `DEFAULT_IMAGE` stays `x0ne-cvm-0-2-1`, used only when
  no reference is given or installed.
- `make run-fixtures RUN_WRITE=1` no longer replaces a file of the tree
  silently: the measurements of a run, or the fixtures of a `RUN_DATE`
  already taken, are replaced only with `RUN_OVERWRITE=1`; otherwise it
  names them and writes nothing. A measurements file naming no image
  and no register, as `0.2.0-beta.6.json` is today, is filled.

## 0.2.0-beta.5 — 2026-10-17

- SECURITY: `x0ne-engine-proxy` checks the image reference's signature
  before it parses the file: `<reference>.sig`, a detached OpenPGP
  signature by a signing subkey of the x0ne archive key pinned in the build
  (`archive_key.rs`, `openpgp.rs`; Ed25519 v4 only, no OpenPGP library).
  Missing, made by another key or subkey, over other bytes, by an expired or
  revoked subkey: exit 99, before a config exists. Before this,
  docs/cloud.md and `cloud status --limits` said the references were
  signed, and nothing checked it.
- A signature by the primary key alone is refused (99), as the TEST key
  of x0ne-OS `make cvm-sign` signs today: references are signed by a
  signing subkey bound to the primary.
- The archive key is written into the source after the signing ceremony;
  this source tree pins no archive key (`RELEASE` is `None`): its release
  build refuses every reference with 99, before it looks for one, and says
  it was built before the signing ceremony. Debug test builds pin a TEST
  key through the `test-archive-key` feature; without debug assertions the
  feature pins nothing, so `cargo test --release -p x0ne-infer` and the
  release `cloud_probe` keep `RELEASE`, and `make ci` runs the release
  tests (`test-release`). A verdict on a reference signed by a key whose user ID
  says TEST says "TEST key, not for release"; it names the subkey by its
  long key ID.
- `sha1` 0.11.0 (RustCrypto) joins the lock for v4 fingerprints, and the
  `x0ne-infer` entry lists `x0ne-infer` itself (the dev-dependency that
  enables `test-archive-key` in its tests); no other entry changed.
- The image reference is schema `x0ne-engine/reference/v2` (x0ne-OS
  `cvm/reference.py`). RTMR1 must hold the image disk's GPT event exactly
  once, equal to `rtmr1.gpt_event_sha384` and before the first boot
  application (EDK2 `DxeTpm2MeasureBootHandler`; the GCE logs of 2026-10-14
  and 2026-10-17 put it there), then the boot applications of
  `rtmr1.boot_applications_sha384` (UKI, then kernel PE) once each, in that
  order. The v1 policy accepted any correctly hashed GPT, a log without the
  UKI when the kernel PE was there, and the UKI twice (adversarial check,
  2026-10-17). The real log of 2026-10-17 passes the v2 reference of its
  image; thirteen changes to its RTMR1 are refused (`reference.rs`), among
  them the GPT after the UKI or the kernel PE, and the pinned digest under
  another event type or over other data. A v1
  reference is refused by name: by the proxy at start (89), by `image
  import` and `up` (2).
- `measurements/0.2.0-beta.5.json` names the RTMR1 and RTMR2 of the
  2026-10-17 run's quote (x0ne-cvm 0.2, disk tar `48180d78…`), unsigned:
  `x0ne-infer` outside cloud mode, `x0ne-infer-ssh-chat` and
  `x0ne-decide-verify` of this version pin them by default.
- Preflight read the spot H100 quota from `regions.get` only. That list had
  no `PREEMPTIBLE_NVIDIA_H100_GPUS` in us-east5, europe-west4 nor us-central1
  on a real project (2026-10-17): every zone was refused (91). Without the
  metric, the limit is now read from the Cloud Quotas API
  (`PREEMPTIBLE-NVIDIA-H100-GPUS-per-project-region`: the region's entry, else
  the default one; none or 0 is 91), and the usage is the H100 GPUs of the
  project's VMs in the region. A 400, 403 or 404 from Cloud Quotas is a
  warning: Google refuses the create if there is no quota, and nothing is
  billed. A zone where `PREEMPTIBLE_CPUS` or `PREEMPTIBLE_LOCAL_SSD_GB` cannot
  hold the machine (a3-highgpu-1g: 26 vCPU, 750 GiB) is skipped; 91 if none
  is left.
- Cloud mode serves a sharded model when the catalog pins its served-model
  digest. The TD checks every shard against the catalog, merges them, and
  serves only if sha256(weights ‖ config.json ‖ tokenizer.json) is the pin
  (`registry::pull_served`): 77 otherwise, 96 for a model with no pin. The
  served digest of `qwen3:8b` is pinned (two pulls from a local mirror,
  2026-10-16); `qwen3:14b` and `qwen3:32b` are refused before any VM, "no
  served digest pinned yet". `qwen3:8b` needs a `--max-run` of 24 min or more
  (boot timeout 18.8 min plus 5).
- The quote adds Google's Confidential Computing surcharge for A3 spot,
  0.4391592 USD/h, read on its pricing page on 2026-10-16, printed with the
  page and the date; `--max-cost` is compared to the total. No Cloud Billing
  SKU is read for it. The fallback table is dated 2026-10-16 and covers
  every region `up` may pick: us-central1 6.60, europe-west4 6.26, us-east5
  3.16 USD/h.
- Ctrl-\ (SIGQUIT) in the chat of `cloud run`, or while `up` serves, killed
  the lifecycle without deleting the VM. It now stops the session like
  Ctrl-C: the VM is deleted.
- `x0ne-engine cloud chat` on a session whose `up` process is gone sent the
  session's API key to whatever listened on its port. Without `--listen`
  and `--key-file`, it now refuses (96) a session no live `up` holds.
- `chat` took a lock held by another process (a second `up` waiting for
  "yes", or a `down`) as proof that the session's `up` lived, and sent the
  key and the question to the dead session's port. It now also requires the
  session's control socket to be served by the pid its state names
  (SO_PEERCRED) and to answer the state's session id, else 96. A second `up`
  serves its socket before it writes its own state (up to 30 s, the relay's
  config); with the dead pid handed out to it again, the pid alone passed.
- `status`, `sweep` and `down` took the same lock as proof that the
  session's `up` lived. With a dead `up` and the lock held by another
  process: `status` said "alive", `sweep` left the dead session's VM out of
  its list, and `down` stopped the second `up` (exit 0) while the dead
  session's VM ran on to `--max-run`. All three now ask the control socket
  for the session id under the lock (not the pid, which `chat` still
  compares): no listener or another session's id is a dead `up`, and
  `down` then refuses (91), naming the VM and `sweep --project`. An `up`
  that holds the lock and does not answer within 2 s (Ctrl-Z, SIGSTOP,
  busy, or older than beta.5) is not taken for dead: `status` says it does
  not answer, `sweep` leaves its VM, `down` refuses (91) and says so.
- SIGUSR1, SIGUSR2, SIGALRM, SIGVTALRM, SIGPROF, SIGIO, SIGPWR, SIGSTKFLT,
  SIGXCPU, SIGXFSZ and the real-time signals ended a serving `up` without
  deleting the VM, left to run until `--max-run`. Each now stops the session
  like Ctrl-C. SIGKILL, faults, SIGTRAP, SIGSYS, SIGABRT and signal 33
  still end it: glibc keeps 33 (SIGSETXID) for itself and its `sigaction`
  refuses it. SIGSTOP freezes it. `--max-run` stays the backstop.
- `image import` caught Ctrl-C, SIGTERM and SIGHUP only: Ctrl-\ (SIGQUIT)
  and the signals above ended it with its transit bucket left in the
  project. It now catches the same signals as `up` and deletes the bucket.
- `cargo deny` and `cargo audit` ignore RUSTSEC-2026-0367, 0368 and 0369
  (`zip` 8.6.0, via `candle-core` 0.11.0 which requires ^8.6): all three are
  in `zip`'s `extract` and `extract_unwrapped_root_dir`, which nothing in
  the graph calls (SECURITY.md).
  Re-examine by 2026-11-17.
- With `--reference`, `image import` and `up` refuse a READY image whose
  recorded disk sha256 is not `image.disk_tar_sha256` (exit 91). beta.4 and
  beta.5 both build `x0ne-cvm-0-2`.
- The TD generates two tokens from a fixed prompt before `ready`, so the
  first question does not pay the GPU's first-run compilation. A failed
  warm-up is a load failure (72).
- `x0ne-engine cloud`, the relay and its chat color their output on a
  terminal: the steps bold, what the proof established green, what it did
  not and the costs yellow, failures red. `NO_COLOR` turns colors off,
  `CLICOLOR_FORCE=1` forces them; into a file or a pipe the output is
  unchanged, byte for byte. The relay's environment now keeps `TERM`,
  `NO_COLOR`, `CLICOLOR_FORCE` and `CLICOLOR` (docs/cloud.md, "Colors").
- On a real `cloud run` (2026-10-17), each line of the relay showed twice:
  its own, `x0ne-engine-proxy: …` on the standard error it inherits, then the
  lifecycle's, indented. `up` and `run` now start it with `--quiet`, a new
  relay flag: progress, verdict and refusals go to the events only, and the
  lifecycle prints them once. `REFUSED` now carries the relay's code, which
  only its own line showed. Started alone, the relay prints as before.

## 0.2.0-beta.4 — 2026-10-16

- `x0ne-engine cloud run <family:tag>`: `up` for one model, then a chat in
  the terminal. The chat is the relay's binary (`x0ne-engine-proxy chat`);
  each answer says whether the relay verified its receipt. `/exit`, Ctrl-D
  and Ctrl-C end the session and delete the VM. `x0ne-engine cloud chat`
  opens the same chat on a serving session. Tested against a fake Compute
  Engine and the real relay with a fake TD; not yet run on Google Cloud.
- `up` and `run` refuse, before the quote, a model that is not in the
  embedded catalog, is sharded, or has no served-model digest (exit 2).
  The catalog is read by one TOML parser, for this check and for the boot
  timeout below.
- A terminal hangup while `up` served skipped the VM deletion (a write to
  the closed terminal panicked). The lifecycle ignores those write errors;
  the VM is deleted.
- The relay's verdict lines are printed at step [3/5]; they were read from
  a field the relay does not send.
- Catalog: `qwen3:8b`, `qwen3:14b` and `qwen3:32b`, pinned to a Hugging Face
  commit with the sha256 of every file. Cloud mode does not serve them yet
  (sharded, no served-model digest). Sizing for one H100 80 GB in
  [`docs/pull-run.md`](docs/pull-run.md).
- `x0ne-engine cloud up` with a model cloud mode does not serve (sharded,
  or no served-model digest): the relay refuses it with 96 before its
  config, so no VM is created. Before, the TD exited 96 after boot.
- `make ci` extracts the commit with files dated at the run: on the shared
  target, a commit older than the previous build was not recompiled.
- Cloud mode runs on the GPU when the config attests one, without
  `--device`: the CPU is only ever `--device cpu`, typed. `--device cuda`
  with a config that attests the CPU only exits 95.
- On a GPU, the context and the prefill chunk are bounded by the memory left
  once the weights are resident (`cuMemGetInfo`), with a reserve of 2 % of the
  card: a longer prompt is a 413, not an out-of-memory mid-generation. Under
  1024 tokens of context the load is refused (exit 72). Computed for
  `qwen3:32b` on an H100 80 GB: about 37,900 tokens, prefill chunk 67.
- `x0ne-engine cloud up`: the boot timeout grows with the model's catalog
  bytes (12 min plus the bytes at 40 MB/s), and a `--max-run` under the boot
  timeout plus 5 min is refused before anything is created (exit 2).
- `measurements/0.2.0-beta.4.json` names no register: no image of this
  version has been measured. Cloud mode does not read this file:
  `x0ne-engine-proxy` pins the image reference.

## 0.2.0-beta.3 — 2026-10-16

- SECURITY: rustls 0.23.46. `cargo deny` reported RUSTSEC-2026-0346 to
  -0349 on 0.23.45, the version beta.2 locked.
- SECURITY: on the TD, TLS handshakes are bounded in time and in number;
  `x0ne-infer` (v1 and `--decide`) and `x0ne-infer-lab` answer 421 to a
  `Host` they do not serve (DNS rebinding). Details below.
- Cloud mode collects the TDX evidence before it pulls the model: off a TD
  it exits 64 with no outbound connection. `--catalog-endpoint <url>`
  stands in for the catalog in tests.
- The first run on GCP TDX + H100 (2026-10-14, beta.2) refused its own
  event log; the CCEL parser now accepts the Spec ID header at index 1 and
  stops at the 0xFF padding after the last event.
  `measurements/0.2.0-beta.2.json` records the RTMR1/RTMR2 of that run's
  test image.
- `x0ne-engine-lab`: the lab server in its own package (below).
- `measurements/0.2.0-beta.3.json` names no register: no image of this
  version has been measured. A release `x0ne-infer` outside cloud mode
  serves only under `--expect-measurement` or `--measurements` (exit 87).
  Cloud mode does not read this file: `x0ne-engine-proxy` pins the image
  reference.

### 2026-10-16 — packaging checks

- `x0ne-engine-cloud --version` and `x0ne-engine-proxy --version` print the
  git commit when `X0NE_GIT_SHA` is set at build time, like `x0ne-engine`
  and `x0ne-infer`; `make deb-check` requires the commit from each of the
  four binaries, not once in the whole output.
- `make deb-repro`: the second build runs without sccache, in its own
  emptied target, so identical `.deb` means two independent compilations
  (`DEB_REPRO_SCCACHE=1` shares the cache again); `deb.json` records the
  sccache use of each build.

### 2026-10-16 — rustls 0.23.46

- SECURITY: `Cargo.lock` moves rustls from 0.23.45 to 0.23.46, which fixes
  RUSTSEC-2026-0346, -0347, -0348 and -0349. No other entry of the lock
  file changed.

### 2026-10-16 — bounded TLS handshakes on the TD; `Host` checked on the plain-HTTP servers

- Cloud mode: a TLS handshake has 10 s to finish, and at most
  `--max-handshakes` (default 256) are in flight. One more drops the oldest
  handshake of the source address (IPv6: its /64) holding the most; drops
  and timeouts are counted and logged at the 1st, 2nd, 4th… Before, a
  socket that never sent its ClientHello was held forever: 600 of them
  against a TD limited to 512 descriptors kept the relay out (accept failed
  with EMFILE); now the relay is served and every silent socket is closed
  within 15 s (`cloud_e2e_tests`). The GCP firewall rule is unchanged
  (`0.0.0.0/0` on 443). The TD only runs this code once the x0ne OS image
  is rebuilt and its measurements republished.
- `x0ne-infer` (v1 and `--decide`) and `x0ne-infer-lab` answer 421 to a
  request whose `Host`, or absolute URI, names anything but `localhost`,
  `127.0.0.1`, `[::1]` (any port), an `--allow-host <host[:port]>` value
  (repeatable) and, for the lab, `x0ne-infer-lab:8477`. A page whose name
  is rebound to the machine is no longer answered (DNS rebinding; Ollama
  CVE-2024-28224). A caller that names the server otherwise needs
  `--allow-host`. There is still no token on these servers.

### 2026-10-14 — the lab in its own package

- `make deb` also builds `x0ne-engine-lab`: `/usr/bin/x0ne-infer-lab` alone,
  `Depends: x0ne-engine`, synopsis `NOT CONFIDENTIAL`. No package depends on,
  recommends or suggests it; it is installed by name (edge channel of a
  local repository: no apt repository is published). The
  `x0ne-engine` package is unchanged (no lab binary, no relation to the lab
  package: `tests/lab_package.rs`, `tests/cloud_source_sweep.rs`).
  `x0ne-engine run` without the binary exits 1 with `apt install
  x0ne-engine-lab` and the warning. `make deb-check` installs both and checks
  the contents of each archive.

## 0.2.0-beta.2 — 2026-10-13

- The attested channel, end to end in simulation: `x0ne-engine cloud`
  drives `x0ne-engine-proxy`, which verifies the TD on the user's machine
  (DCAP, Google's launch endorsement, closed CCEL policy, TDX module, model
  digest, published measurements pinned by default) before any question
  leaves it. Each TLS connection carries its own TDX quote bound to the
  session's exporter, answers a client nonce, has no resumption or 0-RTT
  and only the two TLS 1.3 AES-GCM suites; the TD process is closed to its
  peers. The release ships no SSH path. Nothing has run on TDX hardware.
- `make deb`: a reproducible `x0ne-engine` package (same SHA-256 from two
  builds in two containers) built offline from the commit, holding the
  attested path only: `x0ne-infer`, `x0ne-engine`, `x0ne-engine-cloud`,
  `x0ne-engine-proxy`. No lab binary: `x0ne-engine run` needs
  `x0ne-infer-lab` built from source (`--features not-confidential`). The
  package replaces the `x0ne-infer` package, which ships the same server.
- `measurements/0.2.0-beta.2.json`, like beta.1's, names no register.

### 2026-10-13 — reproducible .deb, attested path only

- `make deb`, `make deb-repro`, `make deb-check` (`docs/ci-local.md`):
  release build of the commit in the CI container, no network, packaged
  with x0ne-OS `scripts/build.sh`; the `x0ne-engine` control file is
  `ci/deb/x0ne-engine.ctl`. Debian version
  `0.2.0~beta.2+git<commit time>.<sha7>`, above `0.2.0~beta1`.
- Tests: `cloud_source_sweep.rs` reads `ci/inside-deb.sh` and the control
  file: a lab or SSH binary, or a missing attested-path binary, is red.
- `x0ne-engine --version` and `x0ne-infer --version` print the git commit
  when `X0NE_GIT_SHA` is set at build time.

### 2026-10-13 — no SSH in the release

- SECURITY: the release archive, its SBOM build and the .deb packaging
  ship the attested path (`x0ne-infer`, `x0ne-engine`, `x0ne-engine-cloud`,
  `x0ne-engine-proxy`) and nothing that reaches SSH or the cloud CLI. The
  SSH demonstration client, renamed `x0ne-infer-ssh-chat`
  (`src/bin/ssh_chat.rs`), needs `--features not-confidential` like the
  lab server, so no release build has it (`tests/lab_option.rs`).
- Tests: every packaging list is resolved against the `[[bin]]` tables and
  each shipped source is read; a lab binary, an SSH or `gcloud` call, or a
  missing attested-path binary turns the test red. On the shipped client
  side the relay binary is the only source that carries a question.

### 2026-10-13 — downgrade, diversion, and a TD process closed to its peers

- SECURITY: the attested channel offers the two TLS 1.3 AES-GCM suites and
  nothing else (`tls::CIPHER_SUITES`). rustls 0.23.45's ring provider also
  offered ChaCha20 and six TLS 1.2 suites in our ClientHello (measured on
  the wire); a ChaCha20-only peer now gets no session at either end.
- Tests (downgrade): a raw TLS 1.2 ServerHello to our client and a raw
  TLS 1.2 ClientHello to our TD (protocol_version alert); documents and
  session quotes under other schema versions (88); a TD that serves the
  document but no session quote gets no key, no fallback to the v2 binding.
- Tests (diversion): a session quote from another platform under the same
  Intel root, or from a TD whose RTMR3 differs (88); a later connection
  steered to a twin TD booted with the same config dies at the handshake,
  before any of its routes. These checks existed; each removed alone turns
  its test red.
- SECURITY: `x0ne-infer` makes itself non-dumpable and sets `RLIMIT_CORE`
  to 0 before anything else (`harden::process`, exit 73 if it cannot).
  Measured on the real binary: `/proc/<pid>` owned by root,
  `/proc/<pid>/mem` EACCES and `PTRACE_ATTACH` EPERM for a process of the
  same user, core limit 0; an ordinary child of the same test is open.
- SECURITY: the TD's session key and both ends' TLS private key DER live
  in `harden::SecretBytes`: `memfd_secret` memory where the kernel has it
  (not readable even through `/proc/self/mem`, tested), else `mlock`ed
  pages with `MADV_DONTDUMP` and `MADV_WIPEONFORK`; zeroed before unmap
  (instrumented drop test). Not on the heap on Linux: construction fails
  instead. The copies ring and rustls make while parsing the TLS key are
  not covered.
- Source test: no shipped source on the attested path runs SSH; the
  demonstration client `x0ne-infer-chat` is the one exception left.
- Test fixture: `FakeIntel::two_platforms`, two PCKs under one root.

### 2026-10-13 — one full handshake per connection; bounded quotes

- SECURITY: TLS resumption and 0-RTT are off at both ends of the attested
  channel. rustls 0.23.45 defaults to a server session cache with two
  TLS 1.3 tickets per handshake and a resuming client; a resumed handshake
  calls neither the client- nor the server-certificate verifier. Now the TD
  keeps no session (`NoServerSessionStorage`), sends no ticket
  (`send_tls13_tickets = 0`), takes no early data (`max_early_data_size = 0`),
  and drops a resumed connection if one ever appears; the relay keeps no
  ticket (`Resumption::disabled()`) and sends no early data.
  One connection = one full handshake = one session quote.
- Tests: our client against a resuming TD, a resuming client asking 0-RTT
  against our TD, a genuine ticket from a resuming twin of the same TD key;
  each sees full handshakes only, no ticket, no early data, one certificate
  check per connection. A control pair with rustls' defaults does resume
  and accept 0-RTT, so the probes see it. Red before (the second connection
  resumed; the TD sent 2 tickets); each side's lines removed alone turn its
  own test red.
- SECURITY (denial of service): `GET /v2/attestation/session` passes a
  quote gate. One quote in flight (also against the document refresh),
  `--max-queue` requests may wait up to 10 s, the next get 503 with
  `Retry-After: 1`; one session quote per connection (the second is 429:
  same exporter, nothing new to prove); a global bucket of `--max-queue + 2`
  quotes refilled at one per second (429 with `Retry-After`). Default
  `--max-queue` 8: 8 waiting, a burst of 10. Sized so the honest relay
  never meets a limit: it needs one quote per new connection and at most
  `--max-queue + 1` new connections at once, plus the document's.
- Errors of a failed quote or re-attestation answer a fixed message; the
  cause stays in the TD's log.
- Tests: a burst of 24 session requests runs one quote at a time, sheds the
  excess with 503 at once, keeps `/v2/ready` answering, then quotes a new
  connection at the nominal cost; a second quote on one connection is 429;
  past the bucket, 429 with the wait; a failed quote names no path. Red
  with the gate removed (before, the hardware lock already serialized
  quotes, but every request queued behind it without bound). The source
  sweep now pins the five TLS settings, the `report_data` line of the
  session route, and the gate before the quote.
- Test hygiene: `a_gcloud_in_path_is_never_run` no longer needs a machine
  without gcloud: the test hides `/usr/bin/gcloud` and
  `/usr/lib/google-cloud-sdk/bin/gcloud` from the binary alone, in its own
  user and mount namespaces (no privilege, the machine untouched). Without
  the hiding, the binary runs the installed gcloud and the test fails.

### 2026-10-13 — one quote per TLS connection (binding v3)

- SECURITY: the v2 binding names the TD's static TLS key; whoever extracts
  it can relay the session and receive the session key. The TD now serves
  `GET /v2/attestation/session`: a TDX quote over `SHA-512("x0ne-infer/v3"
  ‖ exporter ‖ session key ‖ SHA-256(TLS SPKI) ‖ SHA-256(config))`, where
  the exporter is the RFC 8446 exporter of the connection the request came
  on (label `EXPORTER-x0ne-infer-attest/v3`, context the config's client
  nonce). Nothing in the request feeds `report_data`.
- The relay checks it before `POST /v2/key`, on the connection the document
  came on, and on every new connection before its first request
  (`remote_verify::SessionCheck`): same quote header and TD body as the
  document's, same PCK, v3 binding over its own exporter; else 88. A later
  connection that fails stops the session. `TdClient` now drives its own
  HTTP/1.1 connections over tokio-rustls (hyper `client` feature, no new
  crate) instead of reqwest's pool, so no request can leave on an unchecked
  connection.
- Tests: a man in the middle holding the TD's TLS key, a session quote over
  the v2 binding, a quote of another connection, a quote replayed onto a new
  connection; each refused with no key and no question at the TD, and the
  exporter equal at both ends of one connection only. Red before the
  relay's check, green after; removing the comparison turns all four red.
- Cost, synthetic (2026-10-13, release, loopback): check 0.45 ms, new
  checked connection 1.4 to 2.1 ms against 0.31 ms. The real TDX quote is
  not measured.
- Merged with the published measurements: `--measurements` is refused in
  cloud mode like `--expect-measurement` (the client pins the image).

### 2026-10-13 — attack of 2026-10-12 on the attested channel: three fixes

- CCEL policy (`reference.rs`): RTMR1 and RTMR2 are judged as a closed
  list on digests. Every extending event is the reference UKI or a
  reference section, or benign content (separator, EFI action, GPT in
  RTMR1) whose digest is the SHA-384 of its own data. `event_type`, which
  the quote does not cover, decides nothing any more.
- The TD's model digest is compared to the catalog's new `digest_sha256`
  pin (`models.toml`, measured 2026-10-13); an entry without a pin is not
  servable in cloud mode.
- The TDX module is verified (`tcb::tdx_module_status`): MRSIGNERSEAM,
  SEAMATTRIBUTES and the module ISVSVN against Intel's `tdxModule` /
  `tdxModuleIdentities`, per the PCS "Get TDX TCB Info" algorithm; the
  corresponding limitation is gone from `LIVE_LIMITATIONS`.

### 2026-10-12 — the attested channel

- New binary `x0ne-engine-proxy`, the relay the coming `x0ne-engine cloud`
  drives over stdin/stdout: it verifies the TD's attestation document on the
  user's machine — DCAP chain and live Intel PCS, Google's signed launch
  endorsement for the MRTD under the pinned `GCE-cc-tcb-root_1`, CCEL replay
  against an image reference (RTMR1, RTMR2; RTMR3 zero), NRAS per GPU, the
  v2 binding of the session key, the TLS key and the session config into
  `report_data`, the catalog model — then releases the session key over
  mutual TLS 1.3 and serves `/v1/chat/completions` on the loopback with
  verified receipts (`remote_verify.rs`, `relay.rs`, `local_api.rs`).
- `x0ne-infer --cloud-config <file>`: TLS 1.3 with the client pinned by
  SPKI, `/v2/attestation`, `/v2/key`, `/v2/ready`; the model is pulled from
  the catalog into `--model-store`; the environment key, `--decide` and the
  operator pins are refused (95). The v1 routes and `fn main` are unchanged.
- Exit codes added: 87 clock wrong, 88 channel not bound, 89 reference
  unusable, 95 cloud config, 96 pull, 97 TLS, 98 cloud server or local
  endpoint; the relay's control-stream and usage errors are 2.
- Tests: a simulated end to end (the real relay against a fake TD built from
  the real server code; 18 refusals before the key and one after it, a
  model whose digest drifts from the document, none with a question), mTLS
  at the route and nothing without a client certificate, the vendored Google
  root and endorsement,
  the relay as a process, a source sweep (no flag or variable sets an anchor
  or skips a check). Nothing has run on TDX hardware or a GCP VM.
- Dependencies: no new crate; rustls, tokio-rustls, hyper and hyper-util gain
  features (feature-level `Cargo.lock` diff only).

### 2026-10-13 — published measurements, pinned by default

- SECURITY: `measurements/<version>.json` (format 1: `version`, `algorithm`
  sha384, `image`, `registers`, `signature` reserved for the release key) is
  embedded in `x0ne-infer`, `x0ne-infer-chat` and `x0ne-decide-verify` and
  pinned by default; `--expect-measurement` overrides it, `--measurements
  <file>` replaces it. A release build with nothing to pin refuses to serve
  or to verify, exit 87, before any evidence; a debug or lab build warns. A
  file of another version, another format, with an unknown register or a
  signature this version cannot check is refused in every build.
  `x0ne-infer measurements <attestation.json>` prints the file for an image
  that answered. No image has been measured yet: the file of 0.2.0-beta.1
  names no register, so a release serves only under an explicit pin. The
  relay's refusal range in `x0ne-engine-cloud` extends to 87.

### 2026-10-13 — client challenge

- SECURITY: the attestation answers a nonce the CLIENT draws. Until now the
  only nonce was the server's, drawn at boot: one quote verified for every
  client, forever, and a recorded `/attestation` replayed. `GET
  /attestation?nonce=<64 hex>` now returns, under `challenge`, a TDX quote
  taken on request over `SHA-512(context ‖ nonce ‖ session key)`;
  `client::verify_attestation_document` takes a `ClientChallenge` and
  refuses a document that does not answer it, or whose two quotes report
  different images. `x0ne-infer-chat` and `x0ne-decide-verify ask` draw the
  nonce (`/dev/urandom`, 32 bytes); offline `x0ne-decide-verify` takes
  `--nonce`. The NRAS token still answers the boot nonce (stated in
  `client::LIMITATIONS`).

## 0.2.0-beta.1 — 2026-10-13

- First numbered version, a beta: the CLI, the receipt protocol and the
  cloud session commands may still change before 0.2.0. Built as the
  `x0ne-engine` (client: `x0ne-engine`, `x0ne-engine-cloud`,
  `x0ne-infer-lab`) and `x0ne-infer` (server) packages of x0ne OS 0.2.

### 2026-10-11 — security fixes

- Model and config files are read through `fsread::read_capped`: regular
  files only (a link to `/dev/zero` or a FIFO is refused, it used to read
  until killed or block forever), capped per file (config 1 MiB, tokenizer
  64 MiB, weights 128 GiB).
- `x0ne-engine pull` re-hashes an installed model before saying it is up to
  date, and replaces a damaged copy; a source file shorter than the catalog
  is exit 65 with the partial deleted (was exit 69, retried forever); lock
  files are removed on release; installed files are 0640, directories 0750.
  `list` checks sizes and says `DAMAGED`.
- `x0ne-infer` takes `X0NE_INFER_KEY_HEX` out of its environment before any
  thread starts (children no longer inherit it), holds the hex in zeroized
  memory and drops it right after the key release. `/proc/<pid>/environ`
  still shows the exec-time value (measured, tested): a known limit until the
  key travels by another channel.
- The key lease is judged on the monotonic clock as well as the wall clock
  (a wall clock moved back no longer extends it; back by more than 60 s ends
  it), and re-checked once a request holds the model, after the queue.
  `_verdict_of` is gone.

### 2026-10-10 — `x0ne-engine`: pull, run, list, rm from a pinned catalog

- New binary `x0ne-engine` (always built; serves nothing itself): `pull`,
  `run`, `list`, `catalog`, `verify`, `rm`, `path`. `run` execs
  `x0ne-infer-lab` (`--features not-confidential`) on `127.0.0.1:8477` by
  default; `x0ne-infer` is unchanged.
- Catalog `x0ne-infer/catalog/models.toml` (schema 1), embedded: `qwen3:0.6b`,
  `qwen3:1.7b` (sharded), `olmo2:1b`, each pinned to a commit with the size and
  sha256 of every file, measured on 2026-10-10. Validation refuses moving
  revisions, files outside an allow-list (pickle, Python, paths), malformed
  digests, unserved architectures.
- `src/registry`: download with HTTP range resume, https only (loopback
  excepted), size cap, sha256 from disk before install, `auto_map` and
  architecture checks on `config.json`, shard merge, atomic install by rename,
  per-name and per-file `flock` (two names can list the same file), XDG cache
  (`X0NE_ENGINE_HOME` overrides). The loopback exception parses the URL: a
  `http://127.0.0.1:x@host` endpoint is refused.
- `toml` moves from dev-dependencies to dependencies.
- 30 tests, including `pull` against a local server that corrupts, oversends,
  ignores ranges and 404s. Contract: `docs/pull-run.md`.

### 2026-09-28 — `confidential-decide`: attested decisions with receipts (prototype)

- Feature `confidential-decide` (implies nothing, implied by nothing, off by
  default): `x0ne-infer --decide` serves `POST /v1/decide` (encoder only) and
  `/attestation`, no chat, after the usual gate and key release. The GLiClass
  encoder runs on the CPU; `--attest cpu` is the intended product. Sealed
  weights open under the released key. Without the feature `--decide` exits 85
  (it used to be ignored as an unknown argument); `--device` other than `cpu`
  also 85; `--expected-model-digest` is mandatory with `--decide` (86, judged
  before any evidence); a digest mismatch exits 77. The digest covers weights,
  config, tokenizer and calibrator (`gliclass::digest_of`, equal to
  `sha256sum` of the four files concatenated). `GliClass::load_pinned`: no
  openness-table fallback.
- **New receipt protocol `x0ne-decision-receipt/v1`** (`decision_receipt.rs`),
  signed under its own domain `x0ne-infer/decision-receipt/v1\0`: model digest,
  verdict (PCK and registers), quote sha256, commitments to the input and the
  options under a CLIENT-drawn salt (`x0ne.salt_hex`, required), option count,
  outcome by index, timestamps; no text. Chat receipts (`receipt/v1`) are
  unchanged.
- `x0ne-decide-verify` (bin, same feature): the client's replay — quote to the
  pinned Intel root, key binding, signature over the given bytes, pins, quote
  hash, verdict registers, model digest, commitments against the client's own
  request, displayed outcome = signed outcome. `ask` mode checks the quote
  before sending.
- Tests on fixtures only (synthetic quote through the real TDX verifier and
  gate): end to end on a socket, every receipt leaf altered, re-signed
  misstatements, another request, cross-domain signature, pins, lease, refusals.
  Binary scan: a default release `x0ne-infer` holds none of the route, contract
  or receipt-domain strings; with the feature it holds them. Real OpenJev
  through the confidential path on a local workstation's CPU: 116 ms median over HTTP.
  Never run on TDX hardware (§ 5 of its manual test record, which left this
  repository with the lab server).
- `engine-check`/CI: a `confidential-decide` test and clippy step.

### 2026-09-28 — `decide` feature: decision models (prototype)

- Feature `decide` (implies `not-confidential`, independent of `learn`):
  `POST /v1/decide` in `x0ne-infer-lab`. Context, question, 2 to 24 options,
  kind `choice` / `score` / `noul`; answers a distribution, the chosen option
  (always the caller's string, or `null` when abstaining), a confidence and
  `abstain` under `abstain_below`. Contract and bounds in its API document
  (it left this repository with the lab server).
  Absent from `x0ne-infer` (binary scanned for the route and its contract
  marker) and 404 in a lab without `decide`, tested.
- `method: logprob` (`src/decide.rs`): the served generative model scores each
  option by the mean log-probability of its tokens after a fixed chat prompt;
  one prompt pass, then each option on a clone of the prompt's KV cache
  (`Decoder::forward_all`, `KvCache: Clone`, held to a whole-text pass).
- `method: encoder` (`src/gliclass.rs`): GLiClass uni-encoder over candle's
  `modernbert`, ported from gliclass 0.1.20 and Verdict's formatting and
  per-k temperature calibration. `--decision-model-dir`, weights refused unless
  their sha256 is pinned (`--decision-model-sha256`) or listed in
  `openness.rs` (OpenJev, `open-weights`). Unimplemented GLiClass options are
  refused at load; a caller string carrying a label marker is refused (400).
  Tiny random fixture from gliclass + transformers 5.17 in
  `tests/arch/gliclass/` (`scripts/make-gliclass-fixture.py`).
- Measured on CPU (its manual test record): encoder within 5.6e-6 of
  Verdict's PyTorch engine on OpenJev over 28 cases; `logprob` 18/23 on
  OLMo-2 1B, 14/23 on Qwen3-0.6B; no answer outside the list.
- CI: the `lab` job also tests and lints `--features decide`.

### 2026-09-26 — open model families, `learn` feature

- The model family is read from `config.json` (`model_type`, else
  `architectures[0]`); an unknown, missing or contradictory one is refused at
  load with a sentence (`src/arch.rs`). Before, any config was parsed as Qwen3.
- OLMo 2 and OLMo 3 (Ai2, weights, code and data published) are served by a new
  decoder written in elementary tensor operations (`src/decoder.rs`): OLMo's
  post-norm and whole-projection QK-norm, OLMo 3's sliding window (3 layers in
  4) and YaRN on the full-attention layers. Held to transformers 5.17 on tiny
  random models (`tests/arch/`, generated by `scripts/make-arch-fixtures.py`):
  logits, attention, KV-cache generation past the window, gradients. OLMo 2 1B
  Instruct ran end to end on CPU. OLMo 3 has not run with real weights (7B is
  the smallest). Not implemented and therefore refused: `clip_qkv`, RoPE
  scalings other than YaRN, YaRN with `mscale`.
- Qwen3 still runs on candle's `qwen3`, through the same calls: Qwen3-0.6B gave
  byte-identical answers, same digest, before and after (6 prompts, CPU).
- Each family has its own chat template and stop tokens; the OLMo templates
  match transformers' rendering of the published ones, ids included.
  `LoadedModel::chat_prompt` (default: the Qwen3 template) is what both servers
  now call. `CandleQwen3Backend`/`Qwen3Artifacts` are renamed
  `CandleBackend`/`ModelArtifacts`; the old names remain as aliases.
- `src/openness.rs`: `fully-open` / `open-weights` / `unknown`, looked up by the
  sha256 of the weight file. The lab prints it at start-up.
- Feature `learn` (implies `not-confidential`): `/learn` page and five
  introspection routes in `x0ne-infer-lab` — tokens, embeddings with a stable 2D
  projection, next-token distribution, attention per head, one backward pass
  (loss, per-layer gradient norms, input saliency). Contract and bounds in
  its API document (it left this repository with the lab server). Same admission as completions, nothing logged, base model
  only. Absent from `x0ne-infer` and from a lab without `learn` (404), tested.
- CI: the `lab` job also tests and lints `--features learn`. `Containerfile`:
  `--build-arg LAB_FEATURES="cuda learn"` (default unchanged).

### 2026-09-25 — lab container image, stricter lab flags, SIGTERM

- `Containerfile`: `x0ne-infer-lab` built with `cuda not-confidential` for
  compute capability 12.0 on CUDA 13.3.1 (cudarc 0.19.9 refuses 13.4),
  distroless runtime, uid 65532, no shell, ~0.8 GB; base images pinned by
  digest. A `confidential` target is defined and has never been built.
  The GPU test procedure was a manual test record (it left this repository
  with the lab server).
- CI: a `lab` job (tests and clippy with `not-confidential`) and an `image` job
  that builds the image and runs `x0ne-infer/scripts/image-smoke.sh` without a
  GPU, through NVIDIA's stub libcuda in a CI-only target.
- `x0ne-infer-lab` refuses a malformed or missing flag value with exit 2. It
  used to keep the default: `--max-completion-tokens 70O` served up to 4096.
  `--help` and `--version` answer with exit 0 (it exited 2).
- The CUDA device is opened before the weights are read: no GPU is refused
  (exit 79) before 1.5 GB is read, with a line on passing one through CDI.
- SIGTERM and Ctrl-C stop the lab server gracefully. As PID 1 in a container
  it ignored SIGTERM: `podman stop` waited 10 s and killed it.
- `x0ne-infer/scripts/lab-replay.py`: replay prompts against one or more lab
  servers and compare two runs byte for byte.

### 2026-09-23 — RTMR registers read one slot early

- `tdx_quote::parse` read RTMR0 at body offset 280, which is MROWNERCONFIG;
  RTMR0..3 are at 328/376/424/472 (Intel TD Quote v4). Until this fix,
  `rtmr0` carried MROWNERCONFIG, `rtmrN` carried the real RTMR(N-1), and the
  real RTMR3 was never read. Every verdict, signed receipt and
  `--expect-measurement rtmrN=…` pin (server and `x0ne-infer-chat`) since
  the 2026-09-18 image-pinning entry used the shifted labels: a pin written
  against a pre-fix output now compares a different register and refuses.
  `mrtd` and `report_data` were at the right offsets.
- New test `tests/tdx_layout_live.rs` checks every parsed field against the
  vendored real quote at offsets written independently of the parser; the
  synthetic fixtures (`pcs.rs`, `tdx_quote.rs`) now place RTMRs at the real
  offsets — the `pcs.rs` one encoded the same shift, so no test could see it.

### 2026-09-23 — debug TDs refused, lab server, comments

- A TDX quote whose TDATTRIBUTES DEBUG bit is set is refused by
  `pcs::verify_tdx_chain`, hence by the server verifier and by the client,
  and by the structural verifier. Other attribute bits are not judged.
- `x0ne-infer-lab`: the adapter identity covers `adapter_config.json` (a
  changed config re-merges, `model` changes, `x0ne.adapter.config_sha256`);
  a panicking merge no longer blocks adapters until restart; a client that
  hangs up keeps its admission slot until its generation ends; malformed
  bodies get the JSON error; one generation at a time across base and
  adapters, not one per model.
- Comments brought back to the code: `main.rs` exit codes 65-68, `keys.rs`
  (AES-256-GCM is implemented in `seal.rs`; no KEK wrap), `server.rs` (the
  lab binary is another route to the model), `console.html` (the signature
  key is the one the receipt names).

### 2026-09-23 — documentation brought back to the code

- `SECURITY.md` said no feature lets a build serve unattested; the
  `not-confidential` feature builds `x0ne-infer-lab`, which does. Now said.
- The README said the run of 2026-08-20 included a live Intel PCS check.
  It did not: that check came the day after (2026-08-21, below). The link
  the README gave for that run was to a wrong path.
- Newly stated limitations: the TD attributes (debug bit included) are not
  checked; the v0 key is in the process environment from launch; the
  browser console's verdict and environment are the server's word.
- `x0ne-infer-chat` says it is a demonstration: the question is sent before
  any check and staged on the VM's disk. Its "billed" figure is the turn's
  wall-clock time, and now says so.
- `THREAT_MODEL.md`: contradictory rows merged (GPU `ueid`, image pinning),
  model-digest exit code corrected to 77, invariants renumbered.

### 2026-09-19 — a lab binary, opt-in

- `finish_reason` is `"length"` when the token ceiling cut the answer. Both
  servers wrote `"stop"` unconditionally, against what the docs promised.
- The `cuda` feature compiles again: it called a candle method that no longer
  exists, in a `cfg` arm no machine without the CUDA toolkit ever built. First
  run on an RTX 5090 (compute capability 12.0, CUDA 13.4): byte-identical
  output on Qwen3-0.6B across repeated requests (no record of that run is
  published).
- `x0ne-infer-lab`, built only with `--features not-confidential`: serves
  outside any enclave, for tests and classrooms without TEE hardware. No
  attestation, no signed receipt, sealed weights refused, NOT CONFIDENTIAL at
  start-up and in every completion. `x0ne-infer` itself is unchanged and still
  exits 64 outside an enclave, with or without the feature. Never released.

### 2026-09-18 — receipt protocol v1 (BREAKING), GPU identity, clock

- **Breaking: receipts signed before this date do not verify after it.**
  The session key now signs `"x0ne-infer/receipt/v1\0" ‖ payload` instead of
  the bare payload, and the two commitments are
  `SHA-256(label ‖ salt ‖ text)` with distinct labels for prompt and output.
  Before, both commitments were the same function of (salt, text), so an
  opening for one opened the other. `console.html` and `x0ne-infer-chat`
  follow; a test reads the page and requires the same literals.
- A receipt that cannot be serialized is an error and the answer is withheld.
  It used to sign the empty message.
- **Per-GPU NRAS tokens are verified** instead of dropped: same pinned chain
  and nonce as the overall token, `measres == "success"`, and the claims
  common to NVIDIA's two published example policies.
- **The attested GPU must be the local one**: each token's `ueid` must equal
  the serial of the attestation certificate read from the local GPU. The
  derivation is taken from NVIDIA's nvtrust SDK and has not yet met a
  production token; a wrong derivation refuses, it does not admit. New exit
  code 83: local GPU certificate unreadable.
- **A host clock reading more than 300 s earlier than the NRAS token's signed
  `iat` is refused** — a rolled-back clock revives superseded collateral.
  GPU path only; `--attest cpu` still trusts the host clock.
- **Image pinning.** `mrtd` and `rtmr0..3`, read from the verified quote, are
  in every verdict and signed receipt. `--expect-measurement <reg>=<hex>` on
  the server (exit 84 if malformed) and on `x0ne-infer-chat`. The policy field
  existed before and was never read on the cryptographic path.
- **`x0ne-infer-chat` verifies the TDX quote itself** — chain to the pinned
  Intel root, quote bound to the session key, receipt signed by that key. It
  used to print the server's own verdict.
- Dependencies: `axum` 0.8, `thiserror` 2, `sha2` 0.11, `aes-gcm` 0.11,
  `rustls` 0.23.45 (RUSTSEC-2026-0285). The sealed-weights format is held by a
  known-answer vector computed outside this crate: weights sealed by an older
  build still open. `reqwest` stays on 0.12 on purpose — 0.13 swaps the
  crypto provider and moves TLS trust roots to the system store.
- A missing `X0NE_INFER_KEY_HEX` is a loud refusal, never a default.

### 2026-08-22

- Certificate validity windows checked on all three chains (PCK, Intel
  collateral, NRAS `x5c`).
- The Intel collateral signer must be the TCB Signing end-entity certificate.
- The key lease is consulted before each generation: nothing is served on an
  expired attestation.
- `accepted_cpu` and `require_gpu_cc_on` are read by the cryptographic path.
- `--attest <cpu+gpu|cpu>`: a TDX-only product, chosen by flag, never by
  fallback.
- CI uses `--features x0ne-infer/nvml`, not `--all-features`.

### 2026-08-21

- The TDX `report_data` is compared on the path that opens the gate: a
  genuine quote answering someone else's challenge is refused.
- TCB status and QE identity verified against live Intel PCS, fail-closed.
- CUDA inference measured on an H100 in CC mode (no record of that run is
  published).

### 2026-08-20

- First end-to-end run on real hardware (TDX + H100 CC). What is kept of it is
  its recipe, `x0ne-infer/scripts/gcp-cvm.sh`, whose phases docs/running.md
  lists; its output is not published.
