#!/bin/sh
# x0ne Engine installer: downloads a release of x0ne-Engine, verifies it,
# installs the client binaries. Where no release archive fits (a version or a
# platform without one), the way in is the source build (docs/running.md, "Built from source").
#
#   curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/x0ne-labs/x0ne-Engine/main/install.sh | sh
#   curl --proto '=https' --tlsv1.2 -fsSL <same URL> | sh -s -- --version 0.2.0-beta.7
#   sh install.sh [--version VERSION] [--uninstall | --help]
#
# Environment:
#   X0NE_ENGINE_VERSION       release to install (0.2.0-beta.7 or v0.2.0-beta.7);
#                             default: VERSION below. --version takes precedence.
#   X0NE_ENGINE_INSTALL_DIR   where the commands appear, as links; default: ~/.local/bin
#   X0NE_ENGINE_BINARIES_DIR  where the binaries go: yours, never the directory above;
#                             default: ~/.local/lib/x0ne/bin
#   X0NE_ENGINE_RELEASES_URL  releases base URL, for a mirror (https only); default: GitHub
#
# Linux x86_64 with the glibc loader only: the release workflow builds no other
# target. It downloads SHA256SUMS and SHA256SUMS.sig, verifies the signature with
# `ssh-keygen -Y verify` against the release key below, and refuses unless the
# list names the release asked for. Only then it downloads the archive, refuses
# on a missing or mismatching checksum, and, when gh 2.102.0+ is logged in, also
# verifies the build provenance with `gh attestation verify`. The binaries go
# to a directory of their own, which must be yours: it refuses one of another
# account, and removes the write permission of group and others there (it adds
# none). Under a binary's name there, it removes a link, never following it,
# and refuses a directory. It copies the binaries there under names no one else
# could have made, runs the new x0ne-engine and x0ne once, makes the links of
# the commands x0ne, x0ne-engine and x0ne-engine-proxy beside them, then renames
# the binaries into place and the links into the install directory, whose mode
# it never changes, with mv -T: onto each name, never into a directory. x0ne runs a program only from a directory that
# is yours or root's and that group and others cannot write, and ~/.local/bin
# often is group-writable (umask 0002). It ends with x0ne --version, run from
# the binaries' directory, never through a link, and wants in it the version
# line of x0ne-engine.
# A file an earlier install left there under a command's name becomes its link;
# x0ne-engine-cloud, which no one runs by hand, is removed from there. A release
# without x0ne (0.2.0-beta.7 and the releases before it) installs the other three
# binaries and links x0ne-engine and x0ne-engine-proxy; an earlier install's x0ne
# and its link are removed, so that no command is left a link to nothing.
# No sudo, no telemetry: the only requests are the three downloads, plus gh's own
# when it verifies. It never edits a shell startup file.

set -eu

REPO="x0ne-labs/x0ne-Engine"
# The release this file ships with; the release workflow refuses a tag that differs.
# GitHub's releases/latest skips pre-releases, and Engine releases are 0.2.0-beta.N.
VERSION="0.2.0-beta.8"
RELEASES_URL="${X0NE_ENGINE_RELEASES_URL:-https://github.com/${REPO}/releases}"
INSTALL_DIR="${X0NE_ENGINE_INSTALL_DIR:-${HOME}/.local/bin}"
BINARIES_DIR="${X0NE_ENGINE_BINARIES_DIR:-${HOME}/.local/lib/x0ne/bin}"
# The binaries, in BINARIES_DIR; the commands a user types, links in INSTALL_DIR.
BINS="x0ne x0ne-engine x0ne-engine-cloud x0ne-engine-proxy"
LINKS="x0ne x0ne-engine x0ne-engine-proxy"
LOADER="/lib64/ld-linux-x86-64.so.2"
# The release key, the maintainer's SSH key (SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE).
# SHA256SUMS.sig is its signature of SHA256SUMS, namespace x0ne-engine-release.
# Written here only: no variable or option replaces it or skips the check.
SIGNER="dev@x0ne.co"
NAMESPACE="x0ne-engine-release"
ALLOWED_SIGNER='dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y'

say() { printf '%s\n' "$*"; }
die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<EOF
x0ne Engine installer

  sh install.sh                     install or update x0ne-engine (release ${VERSION})
  sh install.sh --version VERSION   install that release instead
  sh install.sh --uninstall         remove the binaries and links this script installs
  sh install.sh --help              this help

The binaries go to their own directory, yours, which group and others cannot
write; the commands x0ne, x0ne-engine and x0ne-engine-proxy are links to them
(a release without x0ne, such as 0.2.0-beta.7: the other two).

Environment: X0NE_ENGINE_VERSION (default: ${VERSION}),
X0NE_ENGINE_INSTALL_DIR, where the commands appear (default: ~/.local/bin),
X0NE_ENGINE_BINARIES_DIR, where the binaries go, another directory
(default: ~/.local/lib/x0ne/bin), X0NE_ENGINE_RELEASES_URL (default: GitHub releases).
EOF
}

# ── Platform and tools ───────────────────────────────────────────────────────

detect_target() {
    case "$(uname -s)" in
        Linux) ;;
        *) die "unsupported OS: $(uname -s) (releases are built for Linux x86_64 only; build from source: docs/running.md, Built from source)" ;;
    esac
    case "$(uname -m)" in
        x86_64 | amd64) arch="x86_64" ;;
        *) die "unsupported CPU: $(uname -m) (releases are built for x86_64 only; build from source: docs/running.md, Built from source)" ;;
    esac
    # Dynamic glibc binaries: without this loader (musl, as on Alpine) they cannot start.
    [ -e "$LOADER" ] ||
        die "no glibc loader at ${LOADER}: the release binaries need glibc (musl systems such as Alpine are not supported)"
    TARGET="${arch}-unknown-linux-gnu"
    ASSET="x0ne-engine-${TARGET}.tar.gz"
}

detect_tools() {
    # Not wget: GNU wget 1.25 follows an https to http redirect even with
    # --https-only, which applies to recursive mode only (measured 2026-11-02).
    command -v curl >/dev/null 2>&1 || die "curl is required"
    for tool in tar gzip awk; do
        command -v "$tool" >/dev/null 2>&1 || die "$tool is required"
    done
    if command -v sha256sum >/dev/null 2>&1; then
        SHA256="sha256sum"
    elif command -v shasum >/dev/null 2>&1; then
        SHA256="shasum -a 256"
    else
        die "sha256sum or shasum is required to verify the download"
    fi
    command -v ssh-keygen >/dev/null 2>&1 ||
        die "ssh-keygen is required to verify the release signature: install OpenSSH 8.1 or later (Debian and Ubuntu: openssh-client; Fedora: openssh; Alpine: openssh-keygen), then run this script again"
    # -Y verify came with OpenSSH 8.1; its usage text names it (8.0's does not).
    ssh-keygen -Y 2>&1 | grep -q -e '-Y verify' ||
        die "this ssh-keygen cannot verify signatures (no 'ssh-keygen -Y verify'): install OpenSSH 8.1 or later, then run this script again"
}

# fetch <url> <file>: fails on any HTTP error, and on any URL or redirect
# that is not https. Prints the last HTTP status, 000 when no response came back.
fetch() {
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL -w '%{http_code}' "$1" -o "$2"
}

# ── Download and verification ────────────────────────────────────────────────

# The tag goes into a URL: ASCII letters and digits, dots, plus and minus
# only. Each is listed: in bash a range follows the locale. Measured with
# bash 5.2.37 under en_US.UTF-8, fr_FR.UTF-8 and C.UTF-8: the list refuses
# every code point that is not ASCII, as the list of digits below does.
resolve_tag() {
    v="${X0NE_ENGINE_VERSION:-$VERSION}"
    case "$v" in
        "" | *[!0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.+-]*) die "invalid version: '${v}' (expected e.g. ${VERSION})" ;;
    esac
    case "$v" in
        v*) TAG="$v" ;;
        *) TAG="v$v" ;;
    esac
}

release_url() {
    printf '%s/download/%s/%s' "$RELEASES_URL" "$TAG" "$1"
}

# The checksum list and its signature come first: nothing else is fetched,
# read, extracted or run before the signature verifies.
download_sums() {
    say "Downloading $(release_url SHA256SUMS)"
    if ! status=$(fetch "$(release_url SHA256SUMS)" "${TMP}/SHA256SUMS"); then
        if [ "$status" = 404 ]; then
            die "no SHA256SUMS for ${TAG}: this release is not published, or this version does not exist. Nothing was installed. Build from source instead: README.md in https://github.com/${REPO}"
        fi
        die "download of SHA256SUMS failed (HTTP status ${status:-000})"
    fi
    if ! status=$(fetch "$(release_url SHA256SUMS.sig)" "${TMP}/SHA256SUMS.sig"); then
        if [ "$status" = 404 ]; then
            die "no SHA256SUMS.sig for ${TAG}: refusing a release without the maintainer's signature. Nothing was installed. Releases before the first signed one are not signed: install a signed release (sh install.sh, or --version X.Y.Z), or build from source: README.md in https://github.com/${REPO}. If ${TAG} should be signed, report it privately: https://github.com/${REPO}/security/advisories/new"
        fi
        die "download of SHA256SUMS.sig failed (HTTP status ${status:-000})"
    fi
}

# The first line of the signed list names the release: an older list, signed
# too, served under this tag's URL is refused.
verify_signature() {
    printf '%s\n' "$ALLOWED_SIGNER" >"${TMP}/allowed_signers"
    if ! out=$(ssh-keygen -Y verify -f "${TMP}/allowed_signers" -I "$SIGNER" -n "$NAMESPACE" \
        -s "${TMP}/SHA256SUMS.sig" <"${TMP}/SHA256SUMS" 2>&1); then
        die "signature verification FAILED: SHA256SUMS of ${TAG} is not signed by the release key (${out:-no output}). Nothing was installed."
    fi
    say "Signature verified: ${out}"
    first=$(awk 'NR == 1 { print; exit }' "${TMP}/SHA256SUMS")
    [ "$first" = "# x0ne-Engine ${TAG}" ] ||
        die "the signed SHA256SUMS is not the list of ${TAG}: its first line is '${first}', not '# x0ne-Engine ${TAG}'. Nothing was installed."
}

download_archive() {
    say "Downloading $(release_url "$ASSET")"
    if ! status=$(fetch "$(release_url "$ASSET")" "${TMP}/${ASSET}"); then
        if [ "$status" = 404 ]; then
            die "no release archive for ${TARGET} (${TAG}): this release has no archive for this platform. Build from source instead: README.md in https://github.com/${REPO}"
        fi
        die "download failed (HTTP status ${status:-000})"
    fi
}

verify_checksum() {
    expected=$(awk -v f="$ASSET" '$2 == f || $2 == "*" f { print $1 }' "${TMP}/SHA256SUMS")
    [ -n "$expected" ] || die "${ASSET} is not listed in SHA256SUMS: refusing to install"
    actual=$($SHA256 "${TMP}/${ASSET}" | awk '{ print $1 }')
    [ "$expected" = "$actual" ] ||
        die "checksum MISMATCH for ${ASSET}: expected ${expected}, got ${actual}. Nothing was installed."
    say "Checksum verified (SHA-256)"
}

# gh_unusable: prints why gh cannot verify the provenance, nothing if it can.
# gh has `attestation` from 2.49 and --signer-workflow from 2.51; 2.51 to 2.55
# cannot read the current Sigstore trusted root (measured 2026-11-05). Before
# 2.97.0 gh matched --signer-workflow as an unescaped regular expression
# (GHSA-mm27-mwq9-fr5g), and before 2.102.0 as a prefix of the workflow's
# identity (GHSA-wjmr-j3rp-mh2g): only 2.102.0 and later are asked, and a gh
# whose version cannot be read is not.
gh_unusable() {
    if ! command -v gh >/dev/null 2>&1; then
        say "the GitHub CLI (gh) is not installed (gh 2.102.0 or later verifies it)"
        return 0
    fi
    v=$(gh --version 2>/dev/null | awk 'NR == 1 { print $3 }')
    major=${v%%.*}
    minor=${v#*.}
    minor=${minor%%.*}
    # Major and minor each a number of 1 to 9 digits without a leading zero,
    # which the test of dash, busybox sh and bash compares (measured), or the
    # version is unreadable (a dev build): it may be older than 2.102.0. The
    # digits are listed: in bash a range follows the locale (measured as for
    # the tag, above).
    for n in "$major" "$minor"; do
        case $n in
            '' | *[!0123456789]* | 0?* | ??????????*)
                say "gh ${v:-(unknown version)} has an unreadable version (gh 2.102.0 or later verifies it)"
                return 0
                ;;
        esac
    done
    if [ "$major" -lt 2 ] || { [ "$major" -eq 2 ] && [ "$minor" -lt 102 ]; }; then
        say "gh ${v} is too old (gh 2.102.0 or later verifies it)"
        return 0
    fi
    if ! gh attestation verify --help 2>&1 | grep -q -e '--signer-workflow'; then
        say "gh ${v:-(unknown version)} has no 'gh attestation verify --signer-workflow' (gh 2.102.0 or later has it)"
        return 0
    fi
    gh auth status >/dev/null 2>&1 || say "gh is not logged in (gh auth login)"
}

# An extra check on top of the signature: the attestation says the release
# workflow built the archive from the tagged source. A gh that cannot verify
# counts as no gh; a gh that verifies and fails stops the install.
verify_provenance() {
    why=$(gh_unusable)
    if [ -n "$why" ]; then
        say "Build provenance not checked: ${why}. The signed SHA256SUMS is the check."
        return 0
    fi
    gh attestation verify "${TMP}/${ASSET}" --repo "$REPO" \
        --signer-workflow "${REPO}/.github/workflows/release.yml" >/dev/null ||
        die "provenance verification FAILED for ${ASSET}. Nothing was installed."
    say "Provenance verified (gh attestation verify)"
}

# ── Install and uninstall ────────────────────────────────────────────────────

# The copies and the commands' links are staged in STAGE, a directory mktemp
# makes in BINARIES_DIR; removed on any exit.
STAGE=
unstage() {
    [ -z "$STAGE" ] || rm -rf "$STAGE"
}

# phys <dir>: its physical path (links resolved) when it exists, else as given.
phys() {
    if [ -d "$1" ]; then
        (CDPATH='' cd -- "$1" && pwd -P)
    else
        printf '%s\n' "${1%/}"
    fi
}

# The commands are links to the binaries: one directory for both would make a
# command a link to itself.
check_dirs() {
    [ "$(phys "$BINARIES_DIR")" != "$(phys "$INSTALL_DIR")" ] ||
        die "X0NE_ENGINE_BINARIES_DIR and X0NE_ENGINE_INSTALL_DIR name the same directory (${BINARIES_DIR}): the binaries need a directory of their own, and the commands are links to them. Nothing was installed."
}

# relpath <from dir> <to file>, both absolute and physical: <to> relative to
# <from>, so that a link keeps working when both move together.
relpath() {
    common=$1
    up=
    while :; do
        case "$2" in "$common"/*) break ;; esac
        common=${common%/*}
        up="../${up}"
    done
    printf '%s%s\n' "$up" "${2#"$common"/}"
}

install_files() {
    tar -xzf "${TMP}/${ASSET}" -C "$TMP"
    src="${TMP}/x0ne-engine-${TARGET}"
    [ -d "$src" ] || die "unexpected archive layout: no x0ne-engine-${TARGET}/ in ${ASSET}"
    # x0ne came after 0.2.0-beta.7: a release without it installs the other three.
    bins=$BINS
    links=$LINKS
    if [ ! -e "${src}/x0ne" ] && [ ! -L "${src}/x0ne" ]; then
        bins=${BINS#x0ne }
        links=${LINKS#x0ne }
    fi
    for bin in $bins; do
        [ -f "${src}/${bin}" ] || die "${bin} is missing from ${ASSET}"
    done
    # The binaries' directory: x0ne runs a program only from a directory that is
    # yours or root's and that group and others cannot write. One of another
    # account is refused before anything is written there; the write permission
    # of group and others is removed, none is added (0700 stays 0700). New
    # parents get 0755.
    (umask 022 && mkdir -p "$BINARIES_DIR") || die "cannot create ${BINARIES_DIR}. Nothing was installed."
    [ -O "$BINARIES_DIR" ] ||
        die "${BINARIES_DIR} belongs to another account: the binaries go to a directory of yours, which no one else can change. Choose another with X0NE_ENGINE_BINARIES_DIR. Nothing was installed."
    chmod go-w "$BINARIES_DIR" ||
        die "cannot remove the write permission of group and others on ${BINARIES_DIR}: x0ne runs its programs only from a directory that they cannot write. Nothing was installed."
    # No one else can write there any more. What someone put there while they
    # could, under a name the install uses, is dealt with before anything is
    # written: a link is removed, never followed (a link to a directory would
    # take the binary into it); a directory, or anything else that is not a
    # regular file, is refused. A .<name>.new is an earlier installer's staged
    # copy: removed.
    for bin in $BINS; do
        for f in "${BINARIES_DIR}/${bin}" "${BINARIES_DIR}/.${bin}.new"; do
            if [ -L "$f" ]; then
                rm -f "$f"
            elif [ -e "$f" ] && [ ! -f "$f" ]; then
                die "${f} is not a regular file, and the install uses that name: remove it, then run this script again. Nothing was installed."
            fi
        done
        rm -f "${BINARIES_DIR:?}/.${bin}.new"
    done
    mkdir -p "$INSTALL_DIR"
    check_dirs
    # Once both exist: the binaries' directory may be where a command goes. A
    # directory, or a link to one, where a command goes is refused before any
    # binary is replaced.
    for link in $LINKS; do
        [ ! -d "${INSTALL_DIR}/${link}" ] ||
            die "${INSTALL_DIR}/${link} is a directory, where the command ${link} goes. Nothing was installed."
    done
    # Staged in a directory that mktemp makes there and that only this account
    # can write: no name in it was there before.
    STAGE=$(mktemp -d "${BINARIES_DIR}/.install.XXXXXX") ||
        die "cannot create a directory in ${BINARIES_DIR}. Nothing was installed."
    # mv -T renames onto a name, never into a directory of that name.
    : >"${STAGE}/.mv"
    mv -fT "${STAGE}/.mv" "${STAGE}/.mv-T" 2>/dev/null ||
        die "this system's mv has no -T (--no-target-directory), which the install needs to put each file onto its name, never into a directory: install GNU coreutils, then run this script again. Nothing was installed."
    rm -f "${STAGE}/.mv-T"
    for bin in $bins; do
        cp "${src}/${bin}" "${STAGE}/${bin}"
        chmod 0755 "${STAGE}/${bin}"
    done
    # Run once where they will live, before anything is replaced: a binary this
    # machine cannot run (glibc too old, noexec mount) leaves the old install.
    # x0ne --help runs nothing else.
    if ! out=$("${STAGE}/x0ne-engine" --version 2>&1); then
        unstage
        die "the downloaded x0ne-engine does not run on this machine: ${out:-no output}. Nothing was installed."
    fi
    if [ "$bins" = "$BINS" ] && ! out=$("${STAGE}/x0ne" --help 2>&1); then
        unstage
        die "the downloaded x0ne does not run on this machine: ${out:-no output}. Nothing was installed."
    fi
    # The commands' links, made there too, where no one else can put anything in
    # their way.
    bindir=$(phys "$BINARIES_DIR")
    cmddir=$(phys "$INSTALL_DIR")
    for link in $links; do
        ln -s "$(relpath "$cmddir" "${bindir}/${link}")" "${STAGE}/link.${link}"
    done
    # Rename, never rewrite: a running binary is replaced, not modified.
    for bin in $bins; do
        mv -fT "${STAGE}/${bin}" "${BINARIES_DIR}/${bin}"
        say "Installed ${BINARIES_DIR}/${bin}"
    done
    # The commands, renamed into place: a file of that name an earlier install
    # left (the binary itself) becomes the link. Others may write the install
    # directory: mv -T replaces what is at that name, a link included, and fails
    # on a directory put there since the check above, never writing into it.
    for link in $links; do
        to=$(relpath "$cmddir" "${bindir}/${link}")
        was=
        if [ -f "${INSTALL_DIR}/${link}" ] && [ ! -L "${INSTALL_DIR}/${link}" ]; then
            was=", in place of an earlier install's copy"
        fi
        mv -fT "${STAGE}/link.${link}" "${INSTALL_DIR}/${link}" ||
            die "installed in ${BINARIES_DIR}, but ${INSTALL_DIR}/${link} could not be made the link to ${link}: remove what is there, then run this script again."
        say "Linked ${INSTALL_DIR}/${link} -> ${to}${was}"
    done
    rmdir "$STAGE"
    STAGE=
    old="${INSTALL_DIR}/x0ne-engine-cloud"
    if [ -f "$old" ] && [ ! -L "$old" ]; then
        rm -f "$old"
        say "Removed ${old}, an earlier install's copy: x0ne-engine runs ${BINARIES_DIR}/x0ne-engine-cloud"
    fi
    last=x0ne
    if [ "$bins" != "$BINS" ]; then
        # An earlier install's x0ne would run this release's programs: it goes, its
        # link first, so that no command is a link to nothing. Another x0ne stays.
        f="${INSTALL_DIR}/x0ne"
        if [ -L "$f" ] && [ "$(readlink "$f")" = "$(relpath "$cmddir" "${bindir}/x0ne")" ]; then
            rm -f "$f"
            say "Removed ${f}, the link to an earlier install's x0ne"
        fi
        f="${BINARIES_DIR}/x0ne"
        if [ -e "$f" ] || [ -L "$f" ]; then
            rm -f "$f"
            say "Removed ${f}, an earlier install's x0ne"
        fi
        say "This release (${TAG}) has no x0ne: the commands are x0ne-engine and x0ne-engine-proxy."
        last=x0ne-engine
    fi
    # Each program's version, run from the binaries' directory, never through a
    # command's link: the install directory may be one that others can write. x0ne
    # --version exits 0 whatever it refuses; the version line of x0ne-engine shows
    # that x0ne runs it.
    want="x0ne-engine ${TAG#v}"
    out=$("${BINARIES_DIR}/${last}" --version 2>&1) ||
        die "installed, but ${BINARIES_DIR}/${last} --version failed: ${out:-no output}"
    printf '%s\n' "$out" | awk -v w="$want" '$0 == w || index($0, w " ") == 1 { f = 1 } END { exit !f }' ||
        die "installed, but ${BINARIES_DIR}/${last} --version printed no line \"${want}\": ${out:-no output}"
    say "$out"
}

check_path() {
    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            say ""
            say "${INSTALL_DIR} is not in your PATH. This script edits no shell file;"
            say "add this line to your shell startup file (~/.profile, ~/.bashrc or ~/.zshrc):"
            say "  export PATH=\"${INSTALL_DIR}:\$PATH\""
            ;;
    esac
}

# The links this script made, the files an install before the links left in
# INSTALL_DIR, then the binaries; nothing else.
uninstall() {
    removed=0
    if [ -d "$INSTALL_DIR" ]; then
        cmddir=$(phys "$INSTALL_DIR")
        bindir=$(phys "$BINARIES_DIR")
        case "$bindir" in /*) ;; *) bindir="$(pwd -P)/${bindir}" ;; esac
        for link in $LINKS; do
            f="${INSTALL_DIR}/${link}"
            if [ -L "$f" ] && [ "$(readlink "$f")" = "$(relpath "$cmddir" "${bindir}/${link}")" ]; then
                rm -f "$f"
                say "Removed ${f}"
                removed=1
            fi
        done
        for bin in x0ne-engine x0ne-engine-cloud x0ne-engine-proxy; do
            f="${INSTALL_DIR}/${bin}"
            if [ -f "$f" ] && [ ! -L "$f" ]; then
                rm -f "$f"
                say "Removed ${f}"
                removed=1
            fi
        done
    fi
    for bin in $BINS; do
        f="${BINARIES_DIR}/${bin}"
        if [ -e "$f" ] || [ -L "$f" ]; then
            rm -f "$f"
            say "Removed ${f}"
            removed=1
        fi
    done
    rmdir "$BINARIES_DIR" 2>/dev/null || true
    [ -n "${X0NE_ENGINE_BINARIES_DIR:-}" ] || rmdir "${HOME}/.local/lib/x0ne" 2>/dev/null || true
    [ "$removed" = 1 ] || say "Nothing to remove in ${INSTALL_DIR} or ${BINARIES_DIR}"
    say "Kept the model cache (\$X0NE_ENGINE_HOME, default ~/.cache/x0ne-engine) and the"
    say "session logs (~/.local/state/x0ne-engine); remove them by hand if you wish."
}

main() {
    action=install
    while [ $# -gt 0 ]; do
        case "$1" in
            -h | --help)
                usage
                exit 0
                ;;
            --uninstall) action=uninstall ;;
            --version)
                [ $# -ge 2 ] || die "--version needs a value (e.g. ${VERSION})"
                X0NE_ENGINE_VERSION=$2
                shift
                ;;
            --version=*) X0NE_ENGINE_VERSION=${1#--version=} ;;
            *)
                usage >&2
                exit 2
                ;;
        esac
        shift
    done
    if [ "$action" = uninstall ]; then
        uninstall
        exit 0
    fi
    resolve_tag
    check_dirs
    detect_target
    detect_tools
    TMP=$(mktemp -d)
    trap 'rm -rf "$TMP"; unstage' EXIT
    trap 'exit 130' INT TERM
    download_sums
    verify_signature
    download_archive
    verify_checksum
    verify_provenance
    install_files
    check_path
}

main "$@"
