# Installing a release

The README's [Install](../README.md#install) gives the one command that
installs the client. This page says what that script does, how to remove
it, the Debian package, and how to verify a release by hand.

It needs curl, and `ssh-keygen` from OpenSSH 8.1 or later (Debian, Ubuntu:
`apt-get install curl openssh-client`; Fedora: `dnf install openssh`). The
slim Debian 13 and Ubuntu 24.04 images have neither, Fedora 43's has no
`ssh-keygen` (measured on 2026-11-19).

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/x0ne-labs/x0ne-Engine/main/install.sh | sh
```

`make install-check` runs `install.sh` against fake releases served on
127.0.0.1, as an ordinary user without network, in Debian 13, Ubuntu 24.04,
Fedora 43 and Alpine 3 containers. What the script does, and nothing else:

- installs the release named on its `VERSION` line (0.2.0-beta.7);
  `--version <v>` or `X0NE_ENGINE_VERSION` picks another
  (`curl ... | sh -s -- --version <v>`);
- stops before any download on an OS other than Linux, a CPU other than
  x86_64, or a system without the glibc loader (Alpine, musl);
- downloads `SHA256SUMS` and `SHA256SUMS.sig` from the release, then
  `x0ne-engine-x86_64-unknown-linux-gnu.tar.gz`, with curl, over https
  only: an http mirror or a redirect to http is refused. It makes no other
  request;
- verifies `SHA256SUMS.sig` with `ssh-keygen -Y verify` (OpenSSH 8.1 or
  later) against the release key written in the script: the maintainer's
  SSH key, `SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE`, which
  signs the release tags too. It refuses if the signature is missing or
  does not verify, if `ssh-keygen` is missing or older than 8.1, or if the
  first line of `SHA256SUMS` names another release than the one asked for.
  No variable or option changes the key or skips the check; nothing is
  downloaded, extracted or run before it;
- refuses to install if the archive is not listed in `SHA256SUMS`, or if
  its SHA-256 differs;
- if the GitHub CLI 2.102.0 or later is installed and logged in, also runs
  `gh attestation verify --signer-workflow` and refuses on failure;
  otherwise says the build provenance is not checked, and why;
- puts the binaries in a directory of their own, `~/.local/lib/x0ne/bin`
  (`X0NE_ENGINE_BINARIES_DIR` to change it): `x0ne`, `x0ne-engine`,
  `x0ne-engine-cloud` and `x0ne-engine-proxy`, or the last three from a
  release without `x0ne` (v0.2.0-beta.7 and those before it). It refuses a
  directory of another account, and removes there the write permission of
  group and others and adds none. Under a binary's name there, it removes a
  link without following it, and refuses a directory or anything else that
  is not a regular file;
- copies the binaries into a new directory it makes there and runs the new
  `x0ne-engine --version`, and `x0ne --help` when the release has `x0ne`,
  before it replaces anything: a binary that does not run there leaves the
  previous install in place;
- renames each binary onto its name, then the links of the commands,
  `x0ne`, `x0ne-engine` and `x0ne-engine-proxy` (the last two from a
  release without `x0ne`), into `~/.local/bin`
  (`X0NE_ENGINE_INSTALL_DIR` to change it), whose mode it leaves as it is:
  onto each name, never into a directory. An earlier install's
  `x0ne-engine` and `x0ne-engine-proxy` there become links, and its
  `x0ne-engine-cloud` is removed;
- ends with `x0ne --version` run from the binaries' directory, never
  through a link (`x0ne-engine --version` for a release without `x0ne`),
  and fails without the version line of `x0ne-engine`. No `sudo`; no shell
  file is edited.

To uninstall, the same pipe with `--uninstall` removes the links it made,
the binaries, and the files an earlier install left in `~/.local/bin`, and
keeps the model cache and the session logs (`sh install.sh --uninstall` if
you downloaded the script):

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/x0ne-labs/x0ne-Engine/main/install.sh | sh -s -- --uninstall
```

A pipe into `sh` runs whatever the server sends: to read the script
first, download it with `curl -fsSLO`, read it, then run `sh install.sh`.

## Debian and Ubuntu package

The release also carries `x0ne-engine_amd64.deb`: the same binaries in
`/usr/bin`, byte for byte (the release workflow checks it), three in
v0.2.0-beta.7 and `x0ne` with them in a release built from this tree. It installs
with `dpkg -i`, runs and removes in Debian 13 and Ubuntu 24.04 containers
(`ENGINE_DEB=<file> make install-check`). It needs `libc6`, `libstdc++6`,
`libgcc-s1` and `ca-certificates`.

The block below stops at the first command that fails: in a new
directory, it downloads `SHA256SUMS` and its signature, verifies the
signature as `install.sh` does, checks that the list is the one of this
release and names the `.deb`, and only then downloads the `.deb`, checks
its SHA-256, and runs `dpkg` as root. It needs curl and `ssh-keygen`
(`openssh-client`); `ci/tests/installer.sh` replays it.

```sh
(
  set -eu
  tag=v0.2.0-beta.7
  url=https://github.com/x0ne-labs/x0ne-Engine/releases/download/$tag
  dir=$(mktemp -d)
  cd "$dir"
  for f in SHA256SUMS SHA256SUMS.sig; do
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL -o "$f" "$url/$f"
  done
  echo 'dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y' > allowed_signers
  ssh-keygen -Y verify -f allowed_signers -I dev@x0ne.co -n x0ne-engine-release -s SHA256SUMS.sig < SHA256SUMS
  first=$(head -n 1 SHA256SUMS)
  test "$first" = "# x0ne-Engine $tag" || { echo "SHA256SUMS is not the list of $tag" >&2; exit 1; }
  line=$(awk '$2 == "x0ne-engine_amd64.deb"' SHA256SUMS)
  test -n "$line" || { echo "x0ne-engine_amd64.deb is not in SHA256SUMS" >&2; exit 1; }
  printf '%s\n' "$line" > asset.sha256
  curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL -o x0ne-engine_amd64.deb "$url/x0ne-engine_amd64.deb"
  sha256sum -c asset.sha256
  sudo dpkg -i "$dir/x0ne-engine_amd64.deb"
)
```

## Verify a release by hand

The same steps, without installing: set `asset` to
`x0ne-engine_amd64.deb` or `install.sh` for the other files `SHA256SUMS`
lists. The asset is downloaded only once the signature and the list
verify.

```sh
(
  set -eu
  tag=v0.2.0-beta.7
  asset=x0ne-engine-x86_64-unknown-linux-gnu.tar.gz
  url=https://github.com/x0ne-labs/x0ne-Engine/releases/download/$tag
  dir=$(mktemp -d)
  cd "$dir"
  for f in SHA256SUMS SHA256SUMS.sig; do
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL -o "$f" "$url/$f"
  done
  echo 'dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y' > allowed_signers
  ssh-keygen -Y verify -f allowed_signers -I dev@x0ne.co -n x0ne-engine-release -s SHA256SUMS.sig < SHA256SUMS
  first=$(head -n 1 SHA256SUMS)
  test "$first" = "# x0ne-Engine $tag" || { echo "SHA256SUMS is not the list of $tag" >&2; exit 1; }
  line=$(awk -v f="$asset" '$2 == f' SHA256SUMS)
  test -n "$line" || { echo "$asset is not in SHA256SUMS" >&2; exit 1; }
  printf '%s\n' "$line" > asset.sha256
  curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL -o "$asset" "$url/$asset"
  sha256sum -c asset.sha256
  echo "verified: $dir/$asset"
)
```

With gh 2.102.0 or later, logged in (`gh auth login`), the build provenance
too, in that directory: the release workflow attests every file
`SHA256SUMS` lists.

```sh
gh attestation verify x0ne-engine-x86_64-unknown-linux-gnu.tar.gz --repo x0ne-labs/x0ne-Engine \
  --signer-workflow x0ne-labs/x0ne-Engine/.github/workflows/release.yml
```

Without a GitHub account, gh stops there (exit 4, "gh auth login"). Fetch
the attestation from GitHub's public API first, which needs no token, then
hand it to gh with `--bundle`. It needs curl and jq; the API answers 60
requests an hour to an address without a token.

```sh
d=$(sha256sum x0ne-engine-x86_64-unknown-linux-gnu.tar.gz | cut -d' ' -f1)
curl --proto '=https' --tlsv1.2 -fsSL "https://api.github.com/repos/x0ne-labs/x0ne-Engine/attestations/sha256:$d" \
  | jq -c '.attestations[].bundle' > bundle.jsonl
gh attestation verify x0ne-engine-x86_64-unknown-linux-gnu.tar.gz --bundle bundle.jsonl \
  --repo x0ne-labs/x0ne-Engine --signer-workflow x0ne-labs/x0ne-Engine/.github/workflows/release.yml
```

For v0.2.0-beta.7, with gh 2.104.0 and no GitHub login (2026-11-20), it
exits 0. On a terminal it prints `Verification succeeded!` and the build
workflow, `.github/workflows/release.yml@refs/tags/v0.2.0-beta.7`; piped,
it prints nothing, and the exit code is the verdict.

Other platforms build from source: the README's
[Quick start](../README.md#quick-start).
