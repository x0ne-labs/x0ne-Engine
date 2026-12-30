# Building and running the server

## Running

Building needs the toolchain of `rust-toolchain.toml` (1.98.1; rustup fetches
it) and a C++ compiler: `tokenizers` compiles `esaxx-rs` from C++. In the
`rust:1.98.1-slim-bookworm` image a fresh clone stops at `esaxx-rs`
(`failed to find tool "c++"`) until `apt install g++` (measured 2026-10-16).

The server requires a TDX guest with `configfs-tsm` (kernel ≥ 6.7). The
default `--attest cpu+gpu` also requires an H100/H200 in confidential-
computing mode and a build with `--features nvml`, and `cuda` for x0ne Core,
which runs on the GPU only; a build without `nvml` has no GPU evidence and
refuses. `--attest cpu`, the CPU-only mode, is refused in this version,
as is `--device cpu` (exit 90; [CHANGELOG](../CHANGELOG.md), 2026-11-04). Before any GPU report is read, NVML must say
confidential computing is on, in its production environment, with devtools
off (`nvmlSystemGetConfComputeState`), and every GPU must be of the
architecture `--gpu-arch` names (`nvmlDeviceGetArchitecture`; `HOPPER`, the
default, or `BLACKWELL`); otherwise exit 74 and nothing goes to NRAS. The
cloud TD judges its GPUs the same way. Tested against a simulated NVML; what
a real H100 answers to these two calls is read on the next run on one.

The build with `cuda` needs `nvcc` from CUDA 13, and the server loads
`libcublas.so.13`. The key is 64 hexadecimal characters. A release build
refuses to start while `LD_LIBRARY_PATH` is set (exit 73): give the loader
the CUDA libraries through `ldconfig`.

```sh
cargo build --release -p x0ne-infer --features "cuda nvml"  # needs the CUDA 13 toolkit
X0NE_INFER_KEY_HEX=<hex> target/release/x0ne-infer \
  --model-dir /path/to/model --listen 127.0.0.1:8477
```

Every failure before the socket is bound exits with a distinct code and a
named reason; nothing binds, nothing decrypts. The server speaks plain HTTP
and serves one generation at a time: one runs, `--max-queue` (8) may wait,
and the next gets 503 with `Retry-After: 5` and `code: "busy"`.
`--max-queue` is for this plain-HTTP server only: the cloud TD
(`--cloud-config`) keeps no queue, a request that finds its model busy gets
that 503 at once, and a `--max-queue` above 0 beside `--cloud-config` is
refused (exit 2, since 2026-11-23). A request has 30 s from its queue
place to send its whole body: past it, it gets 408 and its place is free. A
connection has 61 minutes to send each request head, counted from its accept
or from the end of the answer before: it is closed otherwise, idle or slow,
and an answer is not timed by this. The number of connections is not
bounded. A panic while serving a request is
a 500 for that request; the next one is served. A request whose `Host` is not
`localhost`, `127.0.0.1` or `[::1]` (any port), or a name given with
`--allow-host <host[:port]>`, gets 421: a web page whose name an attacker
rebinds to this machine is not answered (DNS rebinding, as in Ollama's
CVE-2024-28224).

**The `x0ne-infer` binary has no development bypass.** No environment
variable or flag makes it serve outside a verified enclave, and no build
feature changes that: on a machine with no TEE it refuses before it binds
anything. A release build exits 87 first when its measurements file names
no register or has TEST provenance (`"release": false`;
[Pinning an image](pinning.md)); pinned (with `--expect-measurement`, or
`--measurements` of a release run), or in a debug build, it exits 64 (no
evidence); a build that links no engine, as a plain `cargo build` without the
`cuda` feature, exits 80 before that, and a test build with `step-keys`
serves nowhere (88). Contributors work against the library tests, which need no hardware
(`cargo test -p x0ne-infer`); `--help` and `--version` answer without a TEE.
Before them, a release build refuses the loader variables it does not accept,
`LD_LIBRARY_PATH` among them (exit 73).

No apt repository is published. Each release carries the client package,
`x0ne-engine_amd64.deb`, and `dpkg -i` installs it ([install.md](install.md)).
`make deb` builds it locally, but needs `scripts/build.sh`, which the public
x0ne OS repository does not hold ([ci-local.md](ci-local.md)). The package is
`x0ne-engine`, with `x0ne`, `x0ne-engine`, `x0ne-engine-cloud` and
`x0ne-engine-proxy`. This server has no package since 2026-11-04: it serves
only inside an attested enclave, so it ships in the confidential VM's image
only, built with x0ne Core (`cuda nvml`) by the x0ne OS image build
([ci-local.md](ci-local.md#which-recipe-reproduces-which-binary)).

`x0ne-infer/scripts/gcp-cvm.sh` does not serve with this version as it
stands. It is the recipe of the attested run of 2026-08-20 (its header):
it provisioned a confidential machine on GCP and ran the sequence, one phase
at a time, about ten minutes of billed VM. It predates x0ne Core and has not
been run with it: by default it builds without `cuda` and starts the server
with `--device cpu`, which this version refuses (exit 90). With
`X0NE_INFER_CUDA=1` it installs the CUDA 12.6 toolkit, and x0ne Core needs
CUDA 13. No other recipe
in this repository brings up a confidential machine outside
`x0ne cloud`. It downloaded a public model in the clear and generated
a random key on the VM, so it did not exercise sealed weights. Its phases,
kept as the record of that run:

```sh
x0ne-infer/scripts/gcp-cvm.sh create   # then wait-ssh, driver, reboot,
                                       # checks, build, model, measure
export X0NE_INFER_EXPECT="rtmr1=<96 hex> rtmr2=<96 hex>"   # what measure printed
x0ne-infer/scripts/gcp-cvm.sh run      # then fetch
x0ne-infer/scripts/gcp-cvm.sh stop     # the phase that stops the meter
x0ne-infer/scripts/gcp-cvm.sh delete
```

The VM is Ubuntu, not an `x0ne-cvm` image, so the measurements a release
`x0ne-infer` pins by default are not its own: without yours it refuses the VM
(exit 65).
`run` and `console` therefore refuse to start (exit 2, before ssh) until
`X0NE_INFER_EXPECT` names the registers to pin, and pass them as
`--expect-measurement`. `measure` reads them from a fresh quote of the VM
(configfs-tsm, then `x0ne-infer measurements`) and prints the `export` line.
**That is trust on first use, for this development recipe only**: the values
are what the VM reports, not a reference you checked, and `x0ne cloud
up` never pins this way (it pins a signed release reference). When the server
stops before its attestation is served, `run` exits with the server's own
exit code and prints `infer.log`; it no longer waits two minutes to report 65.
`X0NE_INFER_PORT` sets the server's port on the VM's loopback (default 8477).
`tests/gcp_cvm_recipe.rs` plays every phase against a fake `gcloud`, up to
what only a real VM does.

## Built from source

On a Linux system `install.sh` does not cover, or to build the server. Replayed
on Debian 13 (trixie) in a fresh `debian:trixie-slim` container, as an
ordinary user: the first block with the network, the second without. The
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

`rustup toolchain install` installs the compiler `rust-toolchain.toml` pins
(1.98.1, with clippy and rustfmt); `cargo fetch` is the last step that needs
the network.

What to expect:

- `cargo test` passes 1850 tests and ignores 43 (they need model,
  tokenizer or firmware files, a GPU or a wasm build, print timings, or
  write files for another tool), measured on 2026-12-03 on
  the commit that wrote these two numbers, offline in the CI image (Debian
  12) on Linux 6.12.115. No TEE, GPU, CUDA toolkit or network is needed:
  x0ne Core builds with the `cuda` feature only.
  `perl` with its `Digest::SHA` and `git` are needed
  (`scripts/pin-archive-key.sh` and `scripts/pin-transparency-log.sh` run in
  the tests, in git trees the tests make). The two blocks fill
  about 19 GiB of `target/` with Cargo's defaults (2026-11-07, in the
  `debian:trixie-slim` container above), 15.6 GiB in the CI image
  (2026-11-04, Debian 12, which sets `CARGO_INCREMENTAL=0`).
- `x0ne-infer` refuses to start and exits 80: built this way it has no GPU
  engine (no `cuda` feature), and it never falls back to the CPU
  ([Running](#running)).
- `x0ne-engine catalog` lists the eight models the catalog pins: five
  Qwen3, `qwen3:0.6b`, `qwen3:1.7b`, `qwen3:8b`, `qwen3:14b` and
  `qwen3:32b`, then `ministral3:14b`, `gpt-oss:20b` and `gpt-oss:120b`
  ([models](models.md)). Every run of this Engine on x0ne Core listed in
  [hardware runs](hardware-runs.md) used `qwen3:8b`.
- `x0ne-engine cloud …` needs one more binary next to `x0ne-engine`,
  `x0ne-engine-cloud`, which the release archive and the `.deb` carry. From
  source: `cargo build --locked --release -p x0ne-engine-cloud --bin
  x0ne-engine-cloud`. Without it, the command exits 91 and says where it
  looked. The `cloud` commands also need `$XDG_RUNTIME_DIR`, a 0700
  per-user tmpfs that a login session sets: in a container, under ssh
  without logind or from cron, they exit 91 without it
  ([docs/cloud.md](cloud.md#files)).
- The binaries keep their symbols and line tables: `x0ne-infer` is about
  90 MB (89.6 MB in the CI image, Debian 12; 88.6 MB in
  `debian:trixie-slim` on 2026-11-19).
  `ci/strip-release.sh <debug dir> <binary>...` moves them to debug files
  (`x0ne-infer` about 10 MB: 9.9 MB and 9.7 MB), as the packages do; or keep the size
  ([docs/ci-local.md](ci-local.md#built-from-source)).
