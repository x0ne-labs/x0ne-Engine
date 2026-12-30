# x0ne-Engine documentation

## The crates

Seven crates in the workspace, and x0ne Core in a workspace of its own.

| Crate | What it does |
|---|---|
| [`x0ne-infer`](../x0ne-infer) | The server, which refuses by construction to serve outside a cryptographically verified trusted execution environment; also the `x0ne-engine` program and its relay, `x0ne-engine-proxy` ([running.md](running.md)) |
| [`x0ne-confidential`](../x0ne-confidential) | The attestation vocabulary the other crates share: evidence, verdict, policy, key release, receipts |
| [`x0ne-engine-cloud`](../x0ne-engine-cloud) | `x0ne cloud`: quotes, creates, watches and deletes the one confidential GPU VM of a session; it holds the cloud token, never a question ([cloud.md](cloud.md)) |
| [`x0ne-cli`](../x0ne-cli) | The `x0ne` command, which replaces itself with `x0ne-engine`, or with `x0ne-run` or `x0ne-code`, two programs that this repository does not hold ([pull-run.md](pull-run.md)) |
| [`x0ne-sdk`](../x0ne-sdk) | The caller's side, a prototype: checks a TD's attested key and seals a question to it, on the TD's `/v2/e2e/*` routes ([sdk-e2e.md](sdk-e2e.md)) |
| [`x0ne-proxy`](../x0ne-proxy) | x0ne proxy, a preview, on the caller's machine: an OpenAI-compatible API over the sealed path, built on `x0ne-sdk` ([its README](../x0ne-proxy/README.md)) |
| [`x0ne-ohttp`](../x0ne-ohttp) | A prototype of an Oblivious HTTP layer that no x0ne binary uses ([its README](../x0ne-ohttp/README.md)) |
| [`x0ne-core`](../x0ne-core) | x0ne Core, in a workspace of its own (its kernels need `nvcc`), linked by `x0ne-infer` with the `cuda` feature only ([PROVENANCE.md](../x0ne-core/PROVENANCE.md)) |

The SDK was tested on synthetic TDX evidence and ran on an H100 TDX VM on
2026-10-28, 2026-10-30, 2026-10-31, 2026-11-01 and, on x0ne Core,
2026-11-04, under the TEST archive key and log.

Written for operators, and for students and researchers who want to read how
an attested server is made ([related-work.md](related-work.md), `CITATION.cff`).

## The documents

How it works and what it proves:

- [verification.md](verification.md): what a verified verdict proves, what is
  actually verified, receipts, sealed weights, the CPU and GPU halves.
- [limitations.md](limitations.md): the honesty section (stated limitations)
  and what is out of scope.
- [hardware-runs.md](hardware-runs.md): proven on hardware, versus merely
  implemented.
- [benchmarks.md](benchmarks.md): every speed figure kept, all in CC mode,
  with its machine, build, date and raw rows; what was not measured.
- [session-kv-cache.md](session-kv-cache.md): a conversation's KV cache
  kept between its turns, on request: scope, lifetime, zeroing, what the
  receipt signs, what timing still shows, and the CPU measurements.
- [pinning.md](pinning.md): pinning an image, RTMR0 and Google's firmware.
- [../x0ne-infer/THREAT_MODEL.md](../x0ne-infer/THREAT_MODEL.md): the threat
  model and the known attacks.

The cloud path:

- [attested-channel.md](attested-channel.md): the attested channel between
  your machine and the TD, and every check the relay makes. Does not start
  from this source tree yet: no image published.
- [cloud.md](cloud.md): `x0ne cloud`, one confidential GPU VM per
  session, and how to build it.
- [model-key.md](model-key.md): the model key, released after the proof to
  the attested TD only.
- [sdk-e2e.md](sdk-e2e.md): the caller's side, prototype.
- [fleet-directory.md](fleet-directory.md): several TDs behind an untrusted
  gateway, the directory it serves, how x0ne-sdk chooses and verifies a TD,
  and what a gateway must do. Tested against simulated TDs only.

Running and using it:

- [install.md](install.md): installing a release, what the script checks,
  uninstalling, the Debian package, verifying a release by hand.
- [running.md](running.md): building and running `x0ne-infer`.
- [api.md](api.md): what the API honours and refuses, the token ceiling,
  Open WebUI.
- [models.md](models.md): open models, the families the engine implements
  and what it refuses.
- [pull-run.md](pull-run.md): `x0ne` pull, list, rm.
- [learn-manual-test.md](learn-manual-test.md): the model families checked
  against transformers, by hand.

Contributing:

- [testing.md](testing.md): the tests and their fixtures.
- [ci-local.md](ci-local.md): the local CI, `make ci`.
- [BRANCHING.md](BRANCHING.md): branches, commits and releases.
- [related-work.md](related-work.md): related work, and why not vLLM.
