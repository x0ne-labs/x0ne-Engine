<h1 align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg"><img src="docs/assets/logo-light.svg" alt="x0ne Confidential Engine" width="520"></picture></h1>
<p align="center"><strong>Confidential AI inference. Beta.</strong></p>
<p align="center">
  <a href="https://github.com/x0ne-labs/x0ne-Engine/actions/workflows/ci.yml"><img src="https://github.com/x0ne-labs/x0ne-Engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSING.md"><img src="https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Apache--2.0-blue" alt="License: AGPL-3.0 (server), Apache-2.0 (SDK)"></a>
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/rust-1.98%2B-orange?logo=rust&amp;logoColor=white" alt="Rust 1.98+"></a>
  <a href="docs/api.md"><img src="https://img.shields.io/badge/API-OpenAI--compatible-555" alt="OpenAI-compatible API"></a>
  <a href="docs/limitations.md#what-is-left-in-full"><img src="https://img.shields.io/badge/status-beta-yellow" alt="Status: beta"></a>
</p>
<p align="center">
  <a href="https://x0ne.co/engine">Website</a> · <a href="https://x0ne.co/inference">Hosted API (by the month)</a> · <a href="https://inference.x0ne.co/chat/">Chat</a> ·
  <a href="docs/README.md">Documentation</a> · <a href="SECURITY.md">Security</a> · <a href="CHANGELOG.md">Changelog</a>
</p>


x0ne Engine runs an open model in a confidential virtual machine, in your own Google Cloud project:
Intel TDX with one NVIDIA H100, on x0ne Core, x0ne's own engine in Rust and CUDA. Your machine checks
a hardware proof of what runs in the VM before the session key or any question leaves it.

> [!IMPORTANT]
> **Beta.** x0ne Engine is not end-to-end confidential yet, and the cloud
> path does not start from this source tree: no image is published.
> [What is left](docs/limitations.md#what-is-left-in-full) lists what is missing,
> in order.

## Install

Linux, x86_64, glibc. The installer is the release's own `install.sh`, listed in its signed
checksum list. The block below verifies that list against the release key, then the script
against the list, and only then runs it; the script verifies the client the same way, and puts
it in `~/.local/lib/x0ne`, the commands in `~/.local/bin` (elsewhere: the Debian package;
[docs/install.md](docs/install.md)):

```sh
(
  set -eu
  tag=v0.2.0-beta.9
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
later; it stops at the first check that fails, and nothing it downloaded runs before. Each
download is over https only, by a curl that reads no configuration file (`-q`), in 120 seconds
at most, and of less than 64 KiB for the list and for its signature, 1 MiB for the script. A
download whose curl or `head` ends in error stops the block too, with a status that is not 0,
whatever bytes had come: curl's exit status is read apart from them (`rc`). So does a file that
reaches its size (`wc -c`): it may have been cut there.

Or in one line, without that check. This command trusts GitHub's HTTPS and not the release
key: the script it runs is whatever that address serves, and whoever can replace the release's
files there has their script run as you.

```sh
f=$(mktemp /tmp/x0ne-install.XXXXXXXXXX) && chmod 0600 "$f" && rc=$({ { curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 1048576 --max-time 120 https://github.com/x0ne-labs/x0ne-Engine/releases/download/v0.2.0-beta.9/install.sh; echo "$?" >&3; } | head -c 1048576 > "$f"; } 3>&1) && [ "$rc" = 0 ] && [ "$(wc -c < "$f")" -lt 1048576 ] && l=$(head -n 1 "$f") && [ "$l" = '#!/bin/sh' ] && sh "$f"
```

It saves the installer in a new file of its own under `/tmp` (never in the current directory),
with a curl that reads no configuration file (`-q`), held to 120 seconds and, through `head -c`,
to 1 MiB whatever curl's version. curl's exit status reaches the command apart from the bytes
it downloads (on a descriptor of its own, into `rc`): nothing a server sends can pass for it.
The file is run from there only when curl and each `head` ended well (the one that reads its
first line too), when it is smaller than that size and when its first line is a script's. Otherwise the command stops with a status
that is not 0, and nothing has run: when curl is missing, when the download fails, is cut
short or reaches that size, when the file cannot be written, or when what came is no script.

Other platforms [build from source](docs/running.md#built-from-source).

## Quick start

```sh
x0ne-engine pull qwen3:0.6b       # download, and check the SHA-256 of every file
x0ne-engine list                  # the installed models
x0ne-engine verify qwen3:0.6b     # hash the installed files again
```

`x0ne-engine cloud run <model>` creates the VM, checks its proof and opens a chat; ending the chat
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
libraries ([LICENSE](LICENSE)); `x0ne-sdk`, `x0ne-confidential` and `x0ne-ohttp` are under Apache-2.0
([LICENSING.md](LICENSING.md)). For a commercial license of the server, write to contact@x0ne.co.
