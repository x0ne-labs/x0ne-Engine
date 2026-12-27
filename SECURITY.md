# Security policy

x0ne Engine is a security project: the `x0ne-infer` server refuses to serve
without cryptographic proof of the execution environment. Reports that show
a way to reach its socket, its key, or sealed weights without that proof
are the highest-value contribution this project can receive.

## Supported versions

Security fixes go to the latest release only, 0.2.0-beta.10. 0.2.0-beta.7,
0.2.0-beta.8 and 0.2.0-beta.9, the versions published before it, get none.

## Reporting

Please report vulnerabilities privately first: open a GitHub security
advisory (Security → Advisories → Report a vulnerability) on this
repository. You should hear back within 72 hours.

Please do NOT open public issues for exploitable findings before a fix
ships.

## Known advisories

`cargo audit` is the first command many readers run, so here is what it said
and why. Last recorded run: 2026-12-24 (cargo-audit 0.22.2, 1689 advisories,
389 crates; RustSec database at its commit 16b8ab8 of 2026-12-23, no
network during the run), on the root's lock and with nothing ignored
(`.cargo/audit.toml` ignores nothing): no vulnerability, one warning
(`paste`, below). The same run on x0ne Core's lock (46 crates): no
vulnerability, no warning; on the fuzz targets' lock (`fuzz/Cargo.lock`,
336 crates): no vulnerability, one warning (`paste`). Without the network
the run could not read the crates.io index, so it says nothing about yanked
crates. `cargo deny check` (cargo-deny 0.20.2, offline against the vendored
crates, the database at the same commit; policy in `deny.toml`: advisories,
licenses, bans, sources, with the one ignore described below, `paste`)
passed the same day on the root's workspace
(`cargo deny --offline --locked --workspace check`): advisories, bans,
licenses and sources ok, 17 duplicate-version warnings. The run before this
one was of 2026-12-18 (cargo-audit 0.22.2, 1659 advisories, 388 crates;
database at its commit f609dda of 2026-12-18, no network during the run), on
the root's lock and with nothing ignored: no vulnerability, one warning
(`paste`); `cargo deny check`, online, passed that day on the root's
workspace, with no yanked crate. The one before that was of 2026-12-05
(cargo-audit 0.22.2, 1617 advisories, 382 crates; database at its commit
7720381 of 2026-12-05, no network during the run), on the root's lock and
with nothing ignored: no vulnerability, one warning (`paste`); `cargo deny
check`, online, passed that day on the root's workspace. The one before was
of 2026-11-26 (cargo-audit
0.22.2, 1568 advisories, 381 crates; database at its commit c9f6c91 of
2026-11-26, no network during the run), on the root's lock and with
nothing ignored: no vulnerability, one warning (`paste`); `cargo deny
check`, offline against the vendored crates, passed that day. The one
before was of 2026-11-17
(cargo-audit 0.22.2, 1509 advisories, 380 crates; database at its commit
02e2517 of 2026-11-15, no fetch during the run), on the lock with
`rsa` 0.10.0 and with nothing ignored: no vulnerability, one warning
(`paste`). Before the move to `rsa` 0.10.0 the lock held 391 crates
and the same run gave the same result with RUSTSEC-2023-0071 ignored (below).
A first run that day reported three,
RUSTSEC-2026-0523 and RUSTSEC-2026-0524 (`quinn-proto` 0.11.18) and
RUSTSEC-2026-0538 (`quinn-udp` 0.5.15), entered in the database on
2026-11-13: the lock moved to `quinn-proto` 0.11.19 and `quinn-udp` 0.5.16
that day. `quinn` is in `Cargo.lock` and in no build: it is an optional
dependency of `reqwest` 0.12.28 that no feature of this workspace enables
(`cargo tree --workspace --all-features --target all -e all -i quinn-proto`
prints nothing, and nothing for `quinn-udp`, measured the same day), which is
why `cargo deny check`, which reads the resolved dependency graph, had not
reported them. `cargo deny check` (cargo-deny 0.20.2, same database, offline
against the vendored crates as `make ci` runs it; policy in `deny.toml`:
advisories, licenses, bans, sources) passed the same day: advisories, bans,
licenses and sources ok, 24 duplicate-version warnings; offline, it could not
read the crates.io index, so that run says nothing about yanked crates (375
`index-failure` warnings). On 2026-10-23 the
database at its commit 6e86877 reported RUSTSEC-2026-0385 (`ctutils` 0.4.2,
non-constant-time mask generation); the lock moved to `ctutils` 0.4.5 that
day. On 2026-11-03 `cargo deny check`, online this time (crates.io index read,
database at its commit 6c5fedf of that day), refused two things:
`crypto-bigint` 0.7.6, yanked, and RUSTSEC-2026-0429 (`zip` 8.6.0). The lock
moved to `crypto-bigint` 0.7.10 and `ctutils` 0.4.8, which 0.7.10 requires;
the advisory was ignored, with the three other `zip` ones (RUSTSEC-2026-0367,
0368 and 0369), all four in `zip`'s extraction, which nothing called; the
same online check then passed. On 2026-11-14 the lock moved to candle
0.11.1, which requires `zip` ^9.1.3, and to `zip` 9.5.1, where the four are
fixed: their ignores were removed. `cargo deny check`, offline against the
vendored crates and the database fetched that day, then passed: advisories,
bans, licenses and sources ok. On 2026-11-22 the database at its commit
8b75c83 reported RUSTSEC-2026-0592 (`url` 2.5.8, a stack overflow in
`Url::origin()` on nested `blob:` URLs). On 2026-11-23 the root's and
local mode's locks, the two that hold `url`, moved to `url` 2.5.9, which
fixes it, and to `form_urlencoded` 1.2.3, which 2.5.9 requires; both were
two days old, the only exemptions from the 7-day rule of
`.github/dependabot.yml`. Otherwise the three locks moved to the latest
versions their manifests allow that are at least 7 days old and move no
dependency edge across a semver-incompatible version. `cargo deny check`
(cargo-deny 0.20.2, the database fetched again that day, still at 8b75c83,
online: crates.io index read) then passed on the root's and local mode's
workspaces: advisories, bans, licenses and sources ok.
`cargo deny` runs in CI (the `Security` workflow, on
pushes and pull requests to `main` and weekly, and the local `make ci`); no
CI job runs `cargo audit`. Run them yourself rather than trust this date.

Yanked crates are refused (`deny.toml`, `yanked = "deny"`): `yoke-derive`
0.8.3, yanked on crates.io on 2026-09-15, sat in `Cargo.lock` until
2026-10-05, when the lock moved to 0.8.4; `crypto-bigint` 0.7.6, found
yanked on 2026-11-03, left it that day for 0.7.10.

**DSA-6688-1 and DSA-6716-1 — Linux kernel: missing from the confidential VM
images up to 0.2.15, applied in 0.2.17.** Image 0.2.15 runs Debian's linux
6.12.118-1, image 0.2.17 runs 6.12.122-1. Debian's two updates of 2026-12-07
and 2026-12-16 fix 1279 CVEs, the second one in 6.12.122-1. Sorted by the file each one fixes,
against image 0.2.15's kernel configuration and its modules, with about ninety
records read in full, eleven can be reached in that VM: nine by the machine's
host, two by any client that opens a TCP connection. The most serious is
CVE-2026-139100: network packets shaped by the host can make the VM's kernel
write outside a buffer, before anything is decrypted. It stops the VM at least;
running code that way is neither shown nor ruled out. The two a client can
reach (CVE-2026-143240, CVE-2026-143347) take CPU time or skew a count. None of
the eleven is known to hand the VM's memory to the host. All this is read from
the code and the records: nothing was tried. A node on an image up to 0.2.15
has these flaws for as long as it runs.

**CVE-2026-65152 — NVIDIA's Linux kernel driver: present in the confidential
VM images up to 0.2.15, fixed in 0.2.17.** NVIDIA's
security bulletin 5950 of 2026-12-07 (CVSS 3.1: 8.8,
https://github.com/NVIDIA/product-security/tree/main/2026/5950): a local,
unprivileged attacker with access to the GPU's device interfaces could modify
read-only memory shared with the host, up to code execution and escalation
of privileges. On the R595 branch every driver before 595.112.13 has it. This
repository holds no driver; the VM image that x0ne serves from does, 595.91.07
in image 0.2.15, 595.112.13 in image 0.2.17. In that VM the program that serves requests and opens the GPU
is `x0ne-infer`, and no request makes it run a client's code: an attacker would
first have to take control of `x0ne-infer`, then could use this flaw to
leave its sandbox for the VM's kernel. That is read from the image's units
and this code; no exploit was tried. A node on an image up to 0.2.15 has
the flaw for as long as it runs.

**CVE-2026-85670 — `tokenizers`, process abort while loading a crafted
`tokenizer.json`: present; no client request supplies the file.** Published on
2026-09-04 (CNA VulnCheck, CWE-787, CVSS 4.0 availability only;
https://osv.dev/vulnerability/CVE-2026-85670, upstream issue
huggingface/tokenizers#2094). `BpeBuilder::build` sizes a scratch buffer
to the longest vocabulary key, then writes each merge's concatenation into
it: a merge longer than every key panics while the file loads, before any
text is encoded. The lock holds `tokenizers` 0.23.2, which the OSV record gave
on 2026-12-26 as the last affected version. Reproduced on 2026-12-26: a `tokenizer.json`
with the vocabulary `a`, `b` and the merge `a b` panics in
`Tokenizer::from_bytes` ("range end index 2 out of range for slice of
length 1", `model.rs:267`). On 2026-12-26 no 0.23 release fixed it, and the
upstream issue had been closed on 2026-10-31 without a fix. `tokenizers`
1.0.0 (2026-12-15) is a rewrite on new crates (`tk-encode`, `tk-serialize`)
whose BPE builder has no such buffer, with a new API; this tree does not
move to it here. On 2026-12-26 the RustSec database had no entry for it, so
neither `cargo audit` nor `cargo deny` reported it, and OSV's crates.io
query for `tokenizers` 0.23.2 returned none.

Who can hand this tree a `tokenizer.json`: no client request, as of 2026-12-26.
No request field is parsed as a tokenizer file: outside the tests,
`Tokenizer::from_bytes` is called only where a model loads, in
`core_backend.rs` and `candle_backend.rs` for the server and in local
mode's loader (not in this export); a request's text is
encoded by the tokenizer already loaded. In cloud mode the file is the
catalog's: `registry::pull_served` compares the SHA-256 of every file to the
catalog entry, then the served digest, which covers `tokenizer.json`, to the
entry's pin (77), and hands the backend the bytes it hashed. For sealed
weights, `cloud_fetch::pull_base` checks each base file against the catalog
as it is pulled, then the TD reads `config.json` and `tokenizer.json` again
from its model store (`main.rs`) and parses them. Only the
`tokenizer.json` of Ministral 3 is compared first, on Core, to its release's
SHA-256 (`core_tokenizer_check`); for any other model a write to that store
between the pull and the read reaches the parser. Sealed weights of gpt-oss
are refused (96). Local mode
reads `tokenizer.json` once, hashes those bytes against its catalog entry and
parses the same bytes. The server's
catalog is compiled into the binary (`registry/catalog.rs`, `EMBEDDED`): the
pins ship in the binary, not beside the files. `x0ne-infer --model-dir`
reads the operator's own files: without `--expected-model-digest` the operator
pins no digest of the model, and only Core's check of the `tokenizer.json`
of Ministral 3 and of gpt-oss applies (gpt-oss is served, with that option or
without, only under a digest the catalog pins); with it, plaintext weights are compared to it before any backend
parses them (77), sealed ones only on the model loaded. There, a crafted file
stops the operator's process at start. The sealed branch's second read above
is the other read whose bytes, the tokenizer of Ministral 3 aside, meet no pin
before they are parsed. A pinned file that panicked under the
locked `tokenizers` would stop every load of that model, on every TD alike,
not one client's request; the fuzz targets leave tokenizer files out for
the same reason (`fuzz/README.md`). What would make it reachable by a client: a
request that supplies a `tokenizer.json`, or a write to a store that a
client controls.

**RUSTSEC-2026-0662 — `p521`, private key recovery through prehash
signing: fixed, not ignored.** On 2026-12-10 `make ci` refused `p521`
0.14.0 in its step deny once the RustSec database listed the advisory
(`cargo deny check`, database at its commit b6bd079 of that day). The root's
and the fuzz targets' locks moved to `p521` 0.14.1 and `ecdsa` 0.17.1 on
2026-12-10, within a day of their release, an exemption from the 7-day rule like
`serde_json` 1.0.157's; local mode's lock, which has `ecdsa` but no `p521`,
moved to `ecdsa` 0.17.1 too. `p521` reaches this tree only through `hpke`,
under `ohttp` and `x0ne-ohttp`, which builds it with its features
`arithmetic` and `ecdh` only, for key agreement. Its `ecdsa` module needs the
optional `ecdsa-core` dependency, which nothing here turns on, and `ecdsa`
is a dependency of `p256` and `p384` only (`cargo tree -i p521 -e features`
and `cargo tree -i ecdsa` on the root's and the fuzz targets' locks,
2026-12-10): a build from these locks holds no P-521 ECDSA signer.

**RUSTSEC-2026-0650 and RUSTSEC-2026-0649 — `serde_json`: fixed, not
ignored.** On 2026-12-07 the `Security` workflow's `cargo deny check`
refused `serde_json` 1.0.151 for both advisories. The root's, x0ne Core's
and the fuzz targets' locks moved to 1.0.157 on 2026-12-08, a day after its
release, an exemption from the 7-day rule like `curve25519-dalek` 5.1.0's;
x0ne Core's manifest pins it. `serde_json` is built here with its
`raw_value` feature, which `axum`'s `json` feature turns on, and the server
reads a client's request body as a `serde_json::Value`
(`x0ne-infer/src/server.rs`): RUSTSEC-2026-0650 reaches this tree.
Measured on 2026-12-08 with the advisory's own payload, posted as JSON to a
minimal `axum` 0.8.9 server whose handler takes `Json<serde_json::Value>`,
as `server.rs` does, on `tokio::runtime::Runtime::new()`, as
`x0ne-infer/src/main.rs` builds it, with axum's default 2 MiB body limit:
with `serde_json` 1.0.151 a body of 67,691 bytes (70 layers) was answered,
one of 85,361 bytes (80 layers) aborted the server process with a stack
overflow, and so did every larger body tried, up to 1,706,801 bytes; with
1.0.157 each of them got a 422 and the server stayed up. `x0ne-infer`
itself was not run this way, since it refuses to serve outside a verified
TEE. Read with its code, a build of this repository made before this change
can be stopped by one request: rebuild it from this lock.
RUSTSEC-2026-0649 needs code that deserializes a `RawValue` from a
`serde_json::Map`; no code of this repository named `RawValue` on
2026-12-08 (grep of the workspace). Since 2026-12-09 one field does, the
`tlog_consistency` of a verify call of x0ne-sdk's ABI
(`x0ne-sdk/src/abi.rs`), borrowed from the bytes of the call
(`serde_json::from_slice`), never from a `serde_json::Map`.

**RUSTSEC-2026-0620 — `curve25519-dalek`, wrong results on its AVX-512
backend: fixed, not ignored.** `make ci` refused `curve25519-dalek` 5.0.0 in
its steps deny and local once the RustSec database listed it (`cargo deny
check`, offline against the vendored crates). The root's and local mode's
locks moved to 5.1.0 on 2026-12-01, two days after its release, an exemption
from the 7-day rule like `url` 2.5.9's, and the same check passes with it.
Since 2026-12-02 the manifests of `x0ne-infer` and `x0ne-sdk` ask for 5.1.0
at least. In 5.0.0 the AVX-512 backend is compiled only with `--cfg
curve25519_dalek_backend="avx512"` or with the `avx512ifma` and `avx512vl`
target features, which nothing in this repository sets: the builds `make ci`
made of 5.0.0 for the root's workspace took the `simd` backend, which the
advisory says is not affected (measured on 2026-12-02, CHANGELOG.md). A
build of 5.0.0 made with `-C target-cpu=native` on a CPU that has those
features had the AVX-512 backend: rebuild it from this lock.

**RUSTSEC-2023-0071 — `rsa`, Marvin timing sidechannel: fixed, no longer
ignored.** RustSec gives it as patched in `rsa` 0.10.0 and later. The locks
moved from `rsa` 0.9.10 to 0.10.0 on 2026-11-17, and the ignore left
`.cargo/audit.toml` and `deny.toml` that day: `cargo audit` finds no
vulnerability without it. Until that day the advisory was ignored, for this
reason: Marvin recovers a *private* key through timing during RSA
operations that use one, and this crate never holds an RSA private key.
That is still so. `rsa` appears in four source files, and all four only
verify, with public keys (measured by grep of the workspace, 2026-11-17):
`nras.rs` builds a public key from the pinned NVIDIA intermediate 004
certificate and verifies the NRAS leaf's PKCS#1 v1.5 signature under it;
`nras_ocsp.rs` verifies the OCSP responses of that chain under their
signer's public key (PKCS#1 v1.5, SHA-256 or SHA-384); `gce_endorsement.rs`
builds one from the pinned GCE root, verifies the endorsement signer's
certificate under it, then the endorsement under the signer's key
(RSASSA-PSS, SHA-256); `snp.rs` verifies AMD's SEV-SNP certificate chain
(RSASSA-PSS, SHA-384). A private key appears in three of them, `nras.rs`,
`nras_ocsp.rs` and `gce_endorsement.rs`, each time inside a
`#[cfg(all(test, not(x0ne_sdk)))]` module, minting the synthetic chains the
tests verify against; it never ships. `rsa` 0.10 makes PKCS#1 v1.5 an opt-in
feature (`pkcs1v15`); it is on, for the verification of the NRAS leaf and of
the OCSP responses, and the encryption it also compiles is called nowhere.

**RUSTSEC-2024-0436 — `paste`, unmaintained.** A proc-macro: it runs in
the compiler while the crates that use it are built, and its own code is
not linked into a binary. Two crates pull it in. `tokenizers`, a normal
dependency of `x0ne-infer`: every build of `x0ne-infer` runs it, the served
ones included. The image
(`cargo tree -e normal -i paste -p x0ne-infer --features "cuda nvml"`) and
the .deb (`-p x0ne-infer -p x0ne-engine-cloud`, no feature) both reach it
through `tokenizers` 0.23.2 (measured on 2026-11-14). And `gemm`, which
candle uses for matrix multiplication. Since
2026-11-04 candle is the reference of the tests only, on the CPU: the
feature `candle-reference`, which the tests' dev-dependency turns on and no
feature of a build reaches, `cuda` included
(`x0ne-infer/tests/served_build.rs`). The build of the image,
`cargo tree -e normal -p x0ne-infer --features "cuda nvml"`, lists no
`candle-*` crate (277 packages, none of them candle, measured on
2026-11-04). candle stays in `Cargo.lock`
for the tests. Not ignored by `cargo audit` (`.cargo/audit.toml`), which
reports unmaintained crates as warnings, not failures: there the warning
stays visible. `cargo deny`, the check CI runs, ignores it (`deny.toml`), so
CI shows nothing for it.

What would make this live again: an advisory that reports a vulnerability in
`paste`, which is another id and is not ignored, or `paste` becoming code a
binary links. If you are adding either, remove the ignore rather than
reasoning about whether it still applies.

## What the SBOMs list

Each release carries CycloneDX files (`*.cdx.json`). Its binaries `x0ne`,
`x0ne-engine`, `x0ne-engine-cloud` and `x0ne-engine-proxy` also embed their
dependency list, by `cargo auditable` (`cargo audit bin <file>` reads it).
`x0ne-proxy` does not: read `x0ne-proxy.cdx.json`. Both lists come from `cargo metadata`, which unifies
features as Cargo's first resolver did ([RFC 2957](https://rust-lang.github.io/rfcs/2957-cargo-features2.html)):
a feature that a dev-dependency of the workspace turns on counts as on,
among them `candle-reference` and `test-archive-key`, which `x0ne-infer`'s
tests turn on through a dev-dependency on itself. So the lists name crates
that no release binary is built with. Measured on 2026-12-11, on the lock
of this tree: from the three crates of the binaries (`x0ne-infer`,
`x0ne-engine-cloud`, `x0ne-cli`, host target, normal dependencies),
`cargo metadata` reaches 308 packages, the resolver that builds them 259;
the 49 more are the candle crates (`candle-core`, `candle-nn`,
`candle-transformers`), the `gemm` crates, `quinn`, `quinn-proto` and
`quinn-udp`, `zip`, `rand_distr` and 35 others. Nothing is missing:
every crate a binary is built with is in both lists. A scanner that reads
them (`cargo audit bin`, or an SBOM tool) will report an advisory in one of
those 49 against binaries that do not contain it. What the binaries are
built from:

```sh
cargo tree -e normal --target x86_64-unknown-linux-gnu \
  -p x0ne-infer -p x0ne-engine-cloud -p x0ne-cli
```

Not fixed in the release build. `x0ne-infer`'s dev-dependency on itself
accounts for 36 of the 49 (without it `cargo metadata` reaches 272); the
features other dev-dependencies turn on account for the 13 others, `quinn`,
`quinn-proto` and `quinn-udp` among them (measured the same day). Taking
that dev-dependency out changes `Cargo.lock` (the line that records it),
which the release build's `--locked` refuses. `cargo auditable` can take its list
from Cargo's own SBOM output instead, which follows the build: an unstable
Cargo feature, which a stable toolchain enables only under
`RUSTC_BOOTSTRAP` ([cargo-auditable issue 128](https://github.com/rust-secure-code/cargo-auditable/issues/128)),
and the release build does not set it. `THIRD_PARTY_LICENSES.html` lists
every crate of the lock, all features, by design: it is the attribution,
not an inventory.

## Scope notes for researchers

- The limitations listed in `docs/limitations.md` are the boundary of today's
  guarantees. Each verdict's `verifier` string carries the verifier's own
  subset of them, not all of them (the v0 key transport, for
  example, is not in it). A finding inside a stated
  limitation is still worth reporting (it helps prioritize), but it is a
  known gap, not a bypass.
- The `x0ne-infer` binary has no development bypass: no feature, variable
  or flag makes it serve without a verified enclave (outside a TEE it refuses
  before it binds: exit 87 in a release build whose measurements file has
  nothing to pin, else 64, or 80 in a build that links no engine; a test build
  with `step-keys` serves nowhere, 88). A
  report that `x0ne-infer`, built with any features, can be made to serve
  unattested is critical.
- Security-relevant lines in the code are marked `SECURITY:`. Security tests
  are written to state, in their doc-comment, what a failure would mean;
  that convention has not been audited across every test.
