<h1 align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg"><img src="docs/assets/logo-light.svg" alt="x0ne Confidential Engine" width="520"></picture></h1>
<p align="center"><strong>Confidential AI inference. Preview.</strong></p>
<p align="center">
  <a href="https://github.com/x0ne-labs/x0ne-Engine/actions/workflows/ci.yml"><img src="https://github.com/x0ne-labs/x0ne-Engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSING.md"><img src="https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Apache--2.0-blue" alt="License: AGPL-3.0 (server), Apache-2.0 (SDK)"></a>
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/rust-1.98%2B-orange?logo=rust&amp;logoColor=white" alt="Rust 1.98+"></a>
  <a href="docs/api.md"><img src="https://img.shields.io/badge/API-OpenAI--compatible-555" alt="OpenAI-compatible API"></a>
  <a href="#status"><img src="https://img.shields.io/badge/status-preview-yellow" alt="Status: preview"></a>
</p>
<p align="center">
  <a href="https://x0ne.co/engine">Website</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/hardware-runs.md">Hardware runs</a> ·
  <a href="SECURITY.md">Security</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

x0ne Engine runs an open model inside a confidential virtual machine, in your own
Google Cloud account: Intel TDX with one NVIDIA H100, the only setup supported
today. Your machine first asks the VM for a hardware proof of what runs there,
and checks it: no question and no session key go to the VM before that check
says VERIFIED.

> [!IMPORTANT]
> **Preview.** x0ne Engine is not end-to-end confidential yet, and the cloud
> path does not start from this source tree: no image is published and no
> transparency log is pinned. [What is left](#what-is-left) lists what is missing,
> in order.

## Models: catalog, pull, list, verify, rm

`x0ne` is the one command to type: for each command below it replaces
itself with `x0ne-engine`, the program installed next to it, with the same
command line. They are Ollama's model commands, `pull`, `list` and `rm`,
and two more, `catalog` and `verify`. Each name is bound to a Hugging Face
revision and to the SHA-256 of every file: a file whose hash differs is
deleted and the pull fails, so a model is installed only once every file
matches.

```console
$ x0ne catalog
NAME             SOURCE                                     SIZE  ARCH     LICENSE
qwen3:0.6b       Qwen/Qwen3-0.6B                         1.4 GiB  qwen3    Apache-2.0
qwen3:1.7b       Qwen/Qwen3-1.7B                         3.8 GiB  qwen3    Apache-2.0
qwen3:8b         Qwen/Qwen3-8B                          15.3 GiB  qwen3    Apache-2.0
qwen3:14b        Qwen/Qwen3-14B                         27.5 GiB  qwen3    Apache-2.0
qwen3:32b        Qwen/Qwen3-32B                         61.0 GiB  qwen3    Apache-2.0
$ x0ne pull qwen3:0.6b
x0ne-engine: qwen3:0.6b = Qwen/Qwen3-0.6B@c1899de289a0 (qwen3, Apache-2.0, 1.4 GiB)
  LICENSE                               11.1 KiB 100%
  config.json                              726 B 100%
  tokenizer.json                        10.9 MiB 100%
  model.safetensors                      1.4 GiB 100%
x0ne-engine: qwen3:0.6b verified (sha256 of 4 files) and installed, 1.4 GiB downloaded
/home/user/.cache/x0ne-engine/models/qwen3/0.6b
$ x0ne list
NAME             REVISION             SIZE  ARCH     STATUS
qwen3:0.6b       c1899de289a0      1.4 GiB  qwen3    ok (sizes; verify re-hashes)
$ x0ne verify qwen3:0.6b
x0ne-engine: qwen3:0.6b: 4 files match their sha256
$ x0ne rm qwen3:0.6b
x0ne-engine: removed qwen3:0.6b
```

<sub>Captured on 2026-12-03 from a release build of this tree (0.2.0-beta.7) in containers, as an ordinary user with an empty home, the binaries laid out as <code>install.sh</code> lays them out; <code>pull</code> had the network, the other commands none; each download line shows its final state.</sub>

`x0ne path <name>` prints a model's directory, and `x0ne ls` is `x0ne list`.
What `pull` guarantees, the cache and the exit codes:
[docs/pull-run.md](docs/pull-run.md). `x0ne` came after v0.2.0-beta.7: with
that release, type `x0ne-engine` where this page types `x0ne`.

`x0ne run` and `x0ne code` start two other programs, `x0ne-run` and
`x0ne-code`, which are not in this repository nor in its releases: without
them `x0ne` says which one is not installed and exits 127.

## A confidential session: `cloud run`

`x0ne cloud run <model>` is the counterpart of `ollama run`: one model,
one chat, on a confidential GPU VM. It quotes the price, asks "yes", creates
the VM in your Google Cloud project, checks its proof on your machine, then
chats in your terminal; the OpenAI API stays on the loopback for other
clients. `/exit`, Ctrl-D or Ctrl-C ends the session and deletes the VM. The VM
is created with a maximum run duration, `--max-run`, after which it is
deleted, and `x0ne cloud down` deletes it sooner. `cloud run qwen3:8b`
ran on Google Cloud on 2026-10-17, from 0.2.0-beta.5, a build that predates
the reference signature check: VM created, proof VERIFIED, chat, VM deleted
from the chat ([hardware runs](docs/hardware-runs.md)).

Built from this source tree, `cloud run` goes no further than its relay: the
relay pins no transparency log yet and refuses every image reference, so
nothing is asked and nothing is created. Captured on 2026-12-05 from a release
build of this tree, in a container with no network and an empty home:

```console
$ x0ne cloud run qwen3:0.6b --project my-project
x0ne-engine cloud: the relay refused (100): image reference: not in the transparency log this build pins: this build pins no transparency log: no public log of x0ne image references exists yet, so it accepts no image reference; a build made once the log runs pins it, and no flag replaces it; no token was asked, nothing was created
$ echo $?
95
```

<p align="center"><img src="docs/assets/how-it-works.svg" alt="Your application calls the relay on your machine; the relay checks the VM's proof, then talks to it over TLS 1.3 bound to that proof; the VM runs on Intel TDX with an NVIDIA H100 in confidential computing mode." width="100%"></p>

A recorded session, not a command to copy: its relay was a test build and its
reference was signed by the TEST key. With a relay built from this tree, `up`
stops before it asks for the cloud token and creates nothing (exit 95).

```console
$ x0ne-engine cloud up --project <project> --zone us-central1-a --model qwen3:32b \
    --reference /ref/x0ne-cvm-0.2.3.json --max-run 45m --max-cost 5.30 --auth stdin --yes
[1/5] Creating x0ne-engine-<id> in us-central1-a ... done (42 s)
[2/5] Waiting for boot and GPU setup ... done (0 s)
[3/5] Checking the hardware proof on THIS machine. No question and no session key have been sent yet.
      attestation document received; checking it on this machine, no question and no session key sent yet
      CPU   Intel TDX quote genuine, TCB UpToDate / QE UpToDate, TDX module identity matched …
      Firm  Google-endorsed firmware (MRTD c1ee9c16..., svn 2, signed C=USA, ST=WA, L=Kirkland, …
      Image x0ne-cvm 0.2.3 (reference signed 2026-10-18 by archive subkey with key ID …
      GPU   1 GPU(s), confidential computing on (NRAS token, nonce bound to this session)
      Link  TLS key and your session config are bound to this quote
      Model qwen3:32b, digest 745f026c... matches the catalog
      VERIFIED. Limits: x0ne-engine cloud status --limits
[4/5] Releasing the session key to the verified VM ...
      verdict VERIFIED; sending the session key over the attested channel
      key accepted; waiting for the TD to load the model
[5/5] OpenAI API on http://127.0.0.1:8478/v1
```

<sub>Abridged output of the 2026-10-18 run on Google Cloud (<code>a3-highgpu-1g</code>, one H100), as the client printed it, from a test build that served the model on the engine before x0ne Core. What was cut, and a line that run printed wrongly: <a href="docs/hardware-runs.md#the-session-the-readme-shows">hardware runs</a>.</sub>

## What a session gives

- **Verified before any question is sent.** The relay on your machine checks the
  VM's proof: the TDX quote against Intel's collateral fetched live, the image's
  measurements, NVIDIA's verdict on the GPU and the model's digest. Until the
  verdict is VERIFIED, it only asks the VM for that proof; then it releases the
  session key. Verdict VERIFIED on 2026-10-18, 2026-10-25 and 2026-10-28 on
  the engine before x0ne Core, and on 2026-11-04 on x0ne Core, a TEST run
  ([hardware runs](docs/hardware-runs.md)).
- **OpenAI-compatible, for text chats.** A client that sends plain text
  messages points at `http://127.0.0.1:8478/v1` with a local key. Tool calls
  get a 400 and a message whose `content` is an array of parts a 422;
  [docs/api.md](docs/api.md) lists what the API refuses.
- **A signed receipt for every answer.** Signed inside the VM, it names the TDX
  environment, the device that computed the answer (`cuda:0`: x0ne Core runs
  on GPU 0 only) and the model's digest.
- **Sealed by the caller, a prototype.** With `x0ne-sdk` (Rust, or wasm run
  in Node; not yet in a browser tab), your application checks the proof itself
  and seals its request to a key the proof binds; the relay passes it on
  without reading it. A release build of the SDK without `test-anchor`
  admits no image reference yet: it pins the release key but no log
  ([what is left](docs/sdk-e2e.md#what-is-left-in-order)).
  Ran on H100 on 2026-10-28, 2026-10-30, 2026-10-31, 2026-11-01 (the answer
  streamed sealed through the relay) and, on x0ne Core, 2026-11-04:
  [hardware runs](docs/hardware-runs.md) gives the account of each run and
  says what of it is in this repository.
- **Its own inference engine.** The model runs on x0ne Core, written for this
  project in Rust and CUDA: Qwen3 in BF16, on one GPU
  ([`x0ne-core`](x0ne-core/PROVENANCE.md), [benchmarks](docs/benchmarks.md)).

## Status

What ran on real hardware, run by run, the refused runs too, and what each
path protected: [docs/hardware-runs.md](docs/hardware-runs.md).

### What is left

Today, this is **not end-to-end
confidential**, and the cloud path does not start from this source tree: its
relay, built without debug assertions and without `test-archive-key`,
pins the x0ne archive key with primary `4ABAB3DA15976EB6054D030B2467A45BD3127429` since 2026-12-02,
but no transparency log (exit 100), and no image is published.

- On the relay path, the application you type into speaks plain HTTP to the
  relay on your machine: the attested channel starts at the relay, not at
  the application ([docs/cloud.md](docs/cloud.md) says where the text is in
  clear, segment by segment).
- The client-sealed path ran on TDX hardware in five runs of one question
  each, under a TEST archive key and a TEST transparency log; the SDK ran in Node,
  not in a browser tab, and a release build of the SDK without
  `test-anchor` admits no image reference yet. Since 2026-10-31 the SDK keeps the log's
  last verified checkpoint and refuses a log that forks, goes back, or grows
  without a consistency proof, tested on the TEST log, not on hardware.
- Every recorded run used a relay that pinned a TEST archive key or that
  predates the reference signature check: no relay that pins the release
  archive key has run on real hardware.
- The padding hides an answer's exact length from the network, not its size
  class, which the network still reads (measured on loopback). It does not
  hide the length from the VM's host: deduced, not measured in CC mode.
  Since 2026-12-04 the time of a whole answer is not padded: it follows the
  prompt's length and the answer's, a known weakness left open
  ([docs/limitations.md](docs/limitations.md#a-whole-answers-time-is-not-padded)).
  A stream keeps its padding in time.
- RTMR0 is pinned by the image reference to the events of one boot, not
  audited, and no published reference pins it yet.
- No TD staples the OCSP responses of NVIDIA's signing chain yet, so every
  verdict says so.
- A revocation of the archive key reaches you only with a new release.

Each item in full: [docs/limitations.md](docs/limitations.md#what-is-left-in-full).

What we intend, in this order and without a date
([docs/sdk-e2e.md](docs/sdk-e2e.md#what-is-left-in-order) details each step):
the sealed stream opened in a browser tab (the SDK's browser build streams
since 2026-10-31 and ran on hardware from Node on 2026-11-01, not from a
tab); the TD fetching the OCSP responses of
NVIDIA's signing chain (the verifier judges them since 2026-10-31, on
synthetic responders); a third-party relay; for the cloud
path, a public transparency log and a
published image; signed distribution and an external audit.

### What no TEE protects

As with any trusted execution environment: physical attacks on memory and
side channels, a compromise of Intel's, NVIDIA's or Google's roots,
availability and what the traffic shows, the tie between CPU and GPU
evidence on Hopper (made by the TD's software, not by the hardware), the
code of the image a verdict names, and the model's behaviour.
[docs/limitations.md](docs/limitations.md#what-no-tee-protects) and the
[threat model](x0ne-infer/THREAT_MODEL.md) give the whole list.

## Install

Each GitHub release, from v0.2.0-beta.7, carries the client binaries
prebuilt, for Linux on x86_64 with glibc: `x0ne-engine`,
`x0ne-engine-cloud` and `x0ne-engine-proxy`, and `x0ne` in a release built
from this tree (v0.2.0-beta.7 and the releases before it have no `x0ne`).
The server, `x0ne-infer`, runs in the
confidential VM and ships in no release asset. Installing the client
changes nothing in [Status](#status): x0ne Engine is not end-to-end
confidential yet.

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/x0ne-labs/x0ne-Engine/main/install.sh | sh
```

It needs curl and `ssh-keygen` from OpenSSH 8.1 or later, verifies the
signature of the release's checksum list before it downloads the archive,
puts the binaries in `~/.local/lib/x0ne/bin` and links the commands in
`~/.local/bin`: `x0ne-engine` and `x0ne-engine-proxy`, and `x0ne` from a
release that has it.
[docs/install.md](docs/install.md) says what the script checks, how to
uninstall, the Debian package, and how to verify a release by hand. Other
platforms build from source, below.

## Quick start

Replayed on Debian 13 (trixie) in a fresh `debian:trixie-slim` container, as
an ordinary user: the first block with the network, the second without. The
image has no `sudo`: as root, drop `sudo` from the first line.

```sh
sudo apt-get update && sudo apt-get install -y build-essential pkg-config git curl ca-certificates perl
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
. "$HOME/.cargo/env"
# in the source tree:
rustup toolchain install
cargo fetch --locked
```

```sh
cargo test --locked -p x0ne-infer
cargo build --locked --release -p x0ne-infer --bin x0ne-infer --bin x0ne-engine --bin x0ne-engine-proxy
target/release/x0ne-infer --version
target/release/x0ne-infer --model-dir /tmp/none; echo "exit $?"
target/release/x0ne-engine catalog
```

What each line prints, the disk the two blocks fill and the binaries' sizes:
[docs/running.md](docs/running.md#built-from-source). On a TDX guest,
[docs/running.md](docs/running.md) gives the server's requirements and flags.

## The crates

| Crate | What it does |
|---|---|
| [`x0ne-infer`](x0ne-infer) | The inference server, which serves a model only inside a verified TEE: no Intel TDX proof (and, by default, no NVIDIA GPU proof), no key released, no socket bound. Also the `x0ne-engine` command and its relay, `x0ne-engine-proxy`. |
| [`x0ne-confidential`](x0ne-confidential) | The attestation vocabulary the other crates share. |
| [`x0ne-engine-cloud`](x0ne-engine-cloud) | The cloud lifecycle behind `x0ne-engine cloud`: quote, create, watch and delete one confidential GPU VM per session. It holds the cloud token; the relay holds the questions. |
| [`x0ne-cli`](x0ne-cli) | The `x0ne` command: it replaces itself with `x0ne-engine`, `x0ne-run` or `x0ne-code`, taken from the directory it is installed in, and runs nothing else. |
| [`x0ne-sdk`](x0ne-sdk) | The caller's side, a prototype: checks the proof and seals requests to the VM. |
| [`x0ne-ohttp`](x0ne-ohttp) | A prototype that no x0ne binary uses. |
| [`x0ne-core`](x0ne-core) | x0ne Core, the engine `x0ne-infer` runs the model on, in a workspace of its own (its kernels need `nvcc`): `x0ne-core-kernels`, CUDA kernels compiled ahead of time, and `x0ne-core-runtime`, both copied unchanged from x0ne Core ([`PROVENANCE.md`](x0ne-core/PROVENANCE.md)). Linked by `x0ne-infer` with the `cuda` feature only. |

## Documentation

| Read | For |
|---|---|
| [docs/verification.md](docs/verification.md) | what a verified verdict proves, receipts, sealed weights, the CPU and GPU halves |
| [docs/limitations.md](docs/limitations.md) | what is not protected, and what is out of scope |
| [docs/hardware-runs.md](docs/hardware-runs.md) | each run on real hardware, and what never ran on it |
| [FEATURES.md](FEATURES.md) | every feature with its level: measured on hardware (and since which run), tested, prototype, planned, replaced |
| [docs/pinning.md](docs/pinning.md) | measurements, pinning RTMRs, Google's firmware |
| [docs/attested-channel.md](docs/attested-channel.md) | the cloud path's checks, made on your machine; does not start from this tree yet |
| [docs/cloud.md](docs/cloud.md) | `x0ne-engine cloud`: one confidential GPU VM per session; does not start from this tree yet |
| [docs/api.md](docs/api.md) | the OpenAI-compatible API, what it refuses, the token ceiling |
| [docs/install.md](docs/install.md) | installing a release: what the script checks, uninstalling, the Debian package, verifying by hand |
| [docs/pull-run.md](docs/pull-run.md) | `pull`, `list`, `verify`, `rm`: the catalog, what `pull` guarantees, the cache |
| [docs/running.md](docs/running.md) | building and running the server |
| [docs/related-work.md](docs/related-work.md) | related work, and why not vLLM |
| [docs/testing.md](docs/testing.md) | the tests and their fixtures |
| [x0ne-infer/THREAT_MODEL.md](x0ne-infer/THREAT_MODEL.md) | the threat model and the known attacks |

[docs/README.md](docs/README.md) lists the documents of `docs/`.

## x0ne OS

The confidential VM image (`x0ne-cvm`) and its signed image reference come
from x0ne OS, whose repository is not public yet: <https://x0ne.co/x0ne-os/>.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) says what a change must pass before review, and [docs/BRANCHING.md](docs/BRANCHING.md) how branches and releases work.

## Security

Report a vulnerability privately, as [SECURITY.md](SECURITY.md) explains: we answer within 72 hours. Please do not open a public issue for it.

## License

The server is under the GNU Affero General Public License, version 3 only
(AGPL-3.0-only), with an additional permission to combine it with NVIDIA's
CUDA and driver libraries: see [LICENSE](LICENSE). What an application builds in,
`x0ne-sdk`, `x0ne-confidential` and `x0ne-ohttp`, is under Apache-2.0, each
crate with its own `LICENSE`. [LICENSING.md](LICENSING.md) maps every crate,
and [NOTICE](NOTICE) credits third parties.

A commercial license is for whoever the AGPL does not fit: a company that
modifies the server and lets others use it over a network without offering
them the source of its changes, or that ships the server inside a product
under other terms. Write to contact@x0ne.co.
