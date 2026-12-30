<h1 align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg"><img src="docs/assets/logo-light.svg" alt="x0ne Confidential Engine" width="520"></picture></h1>
<p align="center"><strong>Check the server before you send it a prompt.</strong></p>
<p align="center">
  <a href="https://github.com/x0ne-labs/x0ne-Engine/actions/workflows/ci.yml"><img src="https://github.com/x0ne-labs/x0ne-Engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSING.md"><img src="https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Apache--2.0-blue" alt="License: AGPL-3.0 (server), Apache-2.0 (SDK)"></a>
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/rust-1.98%2B-orange?logo=rust&amp;logoColor=white" alt="Rust 1.98+"></a>
  <a href="docs/limitations.md#what-is-left-in-full"><img src="https://img.shields.io/badge/status-beta-yellow" alt="Status: beta"></a>
</p>
<p align="center">
  <a href="https://x0ne.co/engine">Website</a> · <a href="https://x0ne.co/inference">Hosted API (by the month)</a> · <a href="https://x0ne.ai/chat">Chat</a> ·
  <a href="docs/README.md">Documentation</a> · <a href="SECURITY.md">Security</a> · <a href="CHANGELOG.md">Changelog</a>
</p>

x0ne Engine is an open-source LLM inference server for confidential computing, written in Rust, with
an OpenAI-compatible API and its own GPU engine, x0ne Core. It runs on confidential GPUs
([supported hardware](docs/limitations.md#out-of-scope)), in a virtual machine of your own Google
Cloud project. Your machine checks a hardware proof of what runs there before the session key or any
question leaves it.

**Try it now.** [x0ne private chat](https://x0ne.ai/chat) is end-to-end encrypted. With
[x0ne proxy](x0ne-proxy/README.md), x0ne API is end-to-end encrypted. Both use x0ne Engine. In beta.

x0ne also serves the chat page and the code that checks the node, and your browser does not check
that code: a page changed by whoever serves it could leak your messages.

> [!IMPORTANT]
> **Beta.** x0ne Engine is not end-to-end confidential yet, and `x0ne cloud`
> cannot start a session yet: no VM image is published.
>
> What you can use today: the proof check below, without a GPU, and x0ne's
> hosted models from your OpenAI client, through
> [x0ne proxy](x0ne-proxy/README.md), a preview. It checks the server, then
> encrypts each question on your machine.
>
> [What is left](docs/limitations.md#what-is-left-in-full) lists what is missing,
> in order.

## Check a real proof, no GPU needed

```sh
git clone --depth 1 https://github.com/x0ne-labs/x0ne-Engine && cd x0ne-Engine
cargo test -p x0ne-sdk --test real_quote_2026_10_18
```

This repository holds the Intel TDX quote of one of our runs on an H100. The test verifies it, then
cuts, alters or swaps parts of the evidence and expects a refusal each time. It ends with
`28 passed; 0 failed; 1 ignored`: the ignored one needs a firmware file from Google. You need Git,
Rust and a C compiler. This checks our verifier on a recorded proof, not a running server.

## Install

Linux, x86_64, glibc. The installer is the release's own `install.sh`, listed in its signed
checksum list. The block below verifies that list against the release key, then the script
against the list, and only then runs it; the script verifies the client the same way, and puts
it in `~/.local/lib/x0ne`, the commands in `~/.local/bin` (elsewhere: the Debian package;
[docs/install.md](docs/install.md)):

```sh
(
  set -eu
  tag=v0.2.0-beta.11
  url=https://github.com/x0ne-labs/x0ne-Engine/releases/download/$tag
  dir=$(mktemp -d /tmp/x0ne.XXXXXXXXXX)
  cd "$dir"
  for f in SHA256SUMS SHA256SUMS.sig; do
    rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 65536 --max-time 120 "$url/$f" || s=$?; echo "$s" >&3; } | head -c 65536 > "$f"; } 3>&1)
    test "$rc" = 0 || { echo "the download of $f failed (exit status $rc)" >&2; exit 1; }
    test "$(wc -c < "$f")" -lt 65536 || { echo "the download of $f reached its size (65536 bytes)" >&2; exit 1; }
  done
  echo 'dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y' > allowed_signers
  ssh-keygen -Y verify -f allowed_signers -I dev@x0ne.co -n x0ne-engine-release -s SHA256SUMS.sig < SHA256SUMS
  first=$(head -n 1 SHA256SUMS)
  test "$first" = "# x0ne-Engine $tag" || { echo "SHA256SUMS is not the list of $tag" >&2; exit 1; }
  line=$(awk '$2 == "install.sh"' SHA256SUMS)
  test -n "$line" || { echo "install.sh is not in SHA256SUMS" >&2; exit 1; }
  printf '%s\n' "$line" > install.sha256
  rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 1048576 --max-time 120 "$url/install.sh" || s=$?; echo "$s" >&3; } | head -c 1048576 > install.sh; } 3>&1)
  test "$rc" = 0 || { echo "the download of install.sh failed (exit status $rc)" >&2; exit 1; }
  test "$(wc -c < install.sh)" -lt 1048576 || { echo "the download of install.sh reached its size (1048576 bytes)" >&2; exit 1; }
  sha256sum -c install.sha256
  sh install.sh
)
```

The key is the maintainer's, `SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE`, the one
`install.sh` pins for the client. The block needs curl, and `ssh-keygen` from OpenSSH 8.1 or
later; it stops at the first check that fails, and nothing it downloaded runs before.

[docs/install.md](docs/install.md) also has a one-line command without that check: it trusts
GitHub's HTTPS and not the release key, so whoever can replace the release's files there has their
script run as you. It says too how to uninstall, and what happens when another program's `x0ne` is
already in `~/.local/bin`.

Other Linux systems on x86_64 [build from source](docs/running.md#built-from-source). The source
also accepts aarch64, but no build on it is on record. macOS and Windows are not supported.

## Quick start

```sh
x0ne pull qwen3:0.6b       # download, and check the SHA-256 of every file
x0ne list                  # the installed models
x0ne verify qwen3:0.6b     # hash the installed files again
```

These commands download a model and check its files. No program of this release runs a model on
your own machine. To get answers today, use [x0ne proxy](x0ne-proxy/README.md): it is a separate
download, which the installer above does not install, and it needs an x0ne API key.

`x0ne cloud run <model>` creates the VM, checks its proof and opens a chat; ending the chat
deletes the VM. No session starts from this source tree yet: [docs/cloud.md](docs/cloud.md) says why.

## What a session proves

<p align="center"><img src="docs/assets/how-it-works.svg" alt="Your application calls the relay on your machine; the relay checks the VM's proof, then talks to it over TLS 1.3 bound to that proof; the VM runs on Intel TDX with an NVIDIA H100 in confidential computing mode." width="100%"></p>

Before it sends the session key, the relay checks the TDX quote, the image the VM booted, NVIDIA's
verdict on the GPU and the model's digest. Questions then travel over TLS bound to that proof, and
each answer carries a receipt signed in the VM. A verdict names the image that runs; it does not
prove that code free of flaws ([what it proves](docs/verification.md),
[what it does not](docs/limitations.md)).

## More

[Documentation](docs/README.md) · [API](docs/api.md) · [Threat model](x0ne-infer/THREAT_MODEL.md) ·
[Hardware runs](docs/hardware-runs.md) · [Features](FEATURES.md) · [Contributing](CONTRIBUTING.md)

Report a vulnerability privately, as [SECURITY.md](SECURITY.md) explains; we answer within 72 hours.

The server is under AGPL-3.0-only, with an additional permission for NVIDIA's CUDA and driver
libraries ([LICENSE](LICENSE)); `x0ne-sdk`, `x0ne-confidential`, `x0ne-ohttp` and `x0ne-proxy` are
under Apache-2.0 ([LICENSING.md](LICENSING.md)). For a commercial license of the server, write to contact@x0ne.co.
