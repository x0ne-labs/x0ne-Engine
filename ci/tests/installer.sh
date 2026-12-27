#!/bin/sh
# Tests of install.sh against fake releases served on 127.0.0.1: HTTPS with a certificate
# made here, plain HTTP, and an HTTPS redirect to HTTP. Each case runs the installer with
# its own HOME, under which it installs (~/.local/lib/x0ne/<tag>, the commands in
# ~/.local/bin), and a PATH without the real gh. The releases are signed with a TEST key
# made here, which replaces the release key in a copy of install.sh; in the copy most cases
# run, the line that sets PATH to the system's directories does nothing, so that a case can
# give fakes through its own PATH; the cases about PATH run the copy that keeps it.
# The structure of install.sh: PATH set on its second line and never read, TMPDIR, CDPATH,
# TAR_OPTIONS, GZIP and POSIXLY_CORRECT unset on its fourth, TMPDIR never read, no mktemp, no
# cd but the one that resolves HOME; no variable of the environment read but HOME (in
# home_dirs), X0NE_ENGINE_VERSION and X0NE_ENGINE_RELEASES_URL; WORK set only once mkdir made
# its directory and it was seen private; no rm -r at all; no cp, and no mv but of the link
# just made onto its name in the same directory; nothing moved, copied or linked by
# the clean-up; no getent and no getfacl; a link told (-L) before what it leads to is looked
# at (-e); and that check itself on copies that each break it once.
# Cases: install (the default version, --version, X0NE_ENGINE_VERSION; a version that is not
# the name of a release, three numbers of digits alone and what follows - or +, or that is
# empty, refused), the four requests and nothing else, the layout (the four
# binaries and the four license files in ~/.local/lib/x0ne/v<version>, 0755, byte for byte,
# x0ne-proxy beside them, 0755, the rest of its archive under proxy/ there, files 0644 and
# directories 0755, byte for byte and nothing else,
# and its receipt, 0600: their SHA-256 and names, the text of the three links;
# the three commands links to them; the directories made 0755), X0NE_ENGINE_INSTALL_DIR,
# X0NE_ENGINE_BINARIES_DIR and TMPDIR ignored, a PATH whose every program is a fake that
# leaves a trace (none runs); an upgrade (the links switched, the older version kept), the
# same version again (its eight files replaced, a file put there since kept), the layout of
# 0.2.0-beta.8 (its links replaced, the rest kept); what is at a command's name and is no link
# of this script's, a program, a link, a broken one, a directory, a copy of 0.2.0-beta.7:
# refused before anything is written, HOME as it was, its words whole; --replace-x0ne, for
# x0ne alone (a link replaced, never followed); another x0ne that comes while the install is
# at work: refused, kept; three installs at once, and two of two versions, the first held between two
# links (one lock, ~/.local/.x0ne-install.lock: the others refused, each of the three commands
# of one version); an install beside an uninstall held where it reads the directories, and
# beside one held before its lock (never an install that succeeds with its commands gone, nor
# commands that lead to a release removed); a signal as the lock is made, or during the
# clean-up (each of the five): not taken there, nothing left;
# the archive: anything but the top directory and the
# regular files the release packs refused before extraction (a symbolic link, a hard link, a
# device, a pipe, a directory under a program's name, another name, ./, ../ or / names, no
# top directory, a binary missing, no x0ne, license files missing, a name twice, a listing
# cut short), a setuid or group-writable mode, a binary without x, or another owner (root)
# not kept; TAR_OPTIONS not read; a binary that does not run, or an x0ne --version without
# the line of x0ne-engine: refused, the previous install untouched; the link made for a
# command that does not lead to the program installed (a fake ln; as root, ~/.local/bin
# under a mount with nosymfollow): refused, no command changed; started from a directory
# that cannot be opened: installs; the same version again,
# a rename failing or the installer stopped there (SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGPIPE,
# each in the state the run was started with, then set to its default and ignored by GNU env:
# 130 when taken, 1 when ignored on entry, which POSIX leaves a script no way to take; and
# copies of install.sh whose trap 'exit 130' loses SIGPIPE, or is not there, caught): the
# version never away, each
# of its files the old one or the new one, whole, what the refusal says, and the next
# install completes it; a file reaches its name there by a hard link and a rename, never by
# a copy: the release's directory a mount point (a fake ln with link(2)'s error; as root a
# tmpfs, and a directory of the same filesystem bound there, holding a release), or on a
# filesystem without hard links: refused before any file is put there, what it held as it
# was; ~/.local/lib/x0ne itself a bound directory: installed; the name the link is made
# under taken: refused, kept; the x0ne that does not run from the directory it was renamed
# into (a fake mv): refused before any link moves, the commands of the version before as
# they were.
# x0ne-proxy, the second archive of a release, in the same signed list: not listed (refused
# before either archive is requested), not served, another checksum, past the cap (refused,
# no archive listed or extracted, the previous install as it was); anything but its top
# directory, its binary, the nine files packed with it and, under pins/, directories and
# regular files three names deep at most, each name a letter or a digit then letters, digits,
# dots, underscores and hyphens, refused before either archive is extracted (a symbolic link
# or a hard link under pins/, a pipe, ../ and / names, one more file, the binary missing or a
# directory, proxy-pins.py missing, a name twice, no pins.toml, a fourth name, a hidden name, a directory without a
# file, a file with another under it, no top directory, too many entries); its modes and
# owner not kept; an x0ne --version without the line of x0ne-proxy, with a suffix after it,
# or of another version: refused, the previous install untouched, nothing left of what was
# extracted; the hard link that gives x0ne-proxy its second name refused: said; proxy a link
# in the release's directory: refused, nothing put there; the same version again (its files
# the second archive's); an upgrade (the older version whole); --uninstall after it (nothing
# left under ~/.local/lib/x0ne), with a pins file changed since (kept, named, with the
# directories above it), a file of the user's under proxy/ (its directory kept and said),
# a directory under proxy/ that rmdir leaves (said, exit 1), proxy a link (not followed),
# lines of a receipt that lead out of proxy/ (not read), and a receipt of the eight files
# alone, as an install before x0ne-proxy left (gone by as it was).
# The directories, before any request: HOME relative, missing, not yours, through a link
# (resolved by the system: the install goes under the directory it leads to, named by its
# own path), through /proc/self/fd, with a backslash in its path; a directory above HOME
# writable by its group or by others (refused, the chmod named), unless root's and sticky;
# HOME itself so (refused, root's and sticky too); ~/.local, ~/.local/lib, ~/.local/lib/x0ne
# or ~/.local/bin so, or with an access ACL (given chmod go-w, which is said, then used: the
# ACL's mask has no w left), not yours, a link or a file (refused), one that chmod does not
# change (refused); ~/.local/bin unreadable (installs), ~/.local/lib/x0ne unreadable
# (refused); ~/.local/lib/x0ne with a set-group-ID bit, which the work directory inherits
# (installs); ~/.local/bin a mount of a directory of ~/.local/lib/x0ne (refused; as root,
# where unshare allows a mount), a link to it there not followed; a directory made 0755
# under umask 000 and under a default ACL; one made that came out writable by others and
# that chmod does not change (fakes): refused there, nothing made in it; the work directory:
# .install.<pid> in ~/.local/lib/x0ne, 0700, its files 0600, where tar extracts, gone at the
# end; that name there before (refused, kept); the work directory or a file in it not
# private (a mount that ignores modes): refused, and what another account put in such a
# work directory is never installed. The PATH hint: a line for a startup file only under
# directories no other account can take over (none under /tmp), and for a path that a PATH
# entry and a shell line read as it is.
# The signature (missing, not a signature, another key, another namespace, SHA256SUMS
# replaced, the signed list of another release, no release line, no ssh-keygen, an
# ssh-keygen without -Y verify, the key overridden from the environment), refused before
# the archive is downloaded; checksum mismatch, SHA256SUMS missing, archive not listed,
# unsupported OS and CPU, a uname that fails (a fake), an http mirror refused before any request, a
# redirect to http, a URL with a pattern asked once as it is, a .curlrc ignored, no curl, a
# timeout without --foreground (no request); the caps (SHA256SUMS and its signature 65536
# bytes, the archive 128 MiB: past them refused before any use, with curl's cap and with a
# fake curl without it; SHA256SUMS of the cap exactly installs), an answer of no announced
# size and no end for each of the three files, under a file size limit of the system and a
# fake wc: the file never past the cap and one byte, the refusal naming the cap; a size
# that cannot be read, a head without -c, a head that fails, no /dev/fd (a copy of
# install.sh that names another path), each refused; downloads cut short (curl 56 and 18),
# each said as it happened; a server that answers nothing, sends half of the archive, or the
# cap of SHA256SUMS and one byte, then holds the connection open, or sends without end faster
# than a stall, a curl that keeps no limit, and one that ignores SIGTERM: each stopped within
# the time limits (a copy of install.sh whose limits are seconds), timeout stopping the last
# two, killing the last; --uninstall, which goes by the receipt an install leaves in each
# release's directory (the SHA-256 and the name of each of its eight files, the text of its
# three links): the three commands that are links to
# ../lib/x0ne/<the name of a release>/<name>, a line of that release's receipt, and in each
# directory of ~/.local/lib/x0ne with the name of a release the files whose name and SHA-256
# are a line of its receipt, then the receipt and that directory if it holds nothing else,
# nothing else (a command of another program, a link that leads elsewhere, out with
# .., into a directory that has not the name of a release (that of 0.2.0-beta.8 too), by its
# absolute path, through a link in ~/.local/lib/x0ne, by two parts or with a final line
# feed, a directory named v_notes, vendor or "v1 backup", a file or a directory of the
# user's in a release's directory, a release's name that is a link; a release's directory
# without a receipt, or with one that is not a regular file of the user's that no other
# account can write, and the commands that lead into it; a file changed since, a link or a
# directory under the name of one: kept, and named), nothing to
# remove, nothing in a directory that was not there when checked, a link that cannot be
# read, a release's directory that is not the user's, a name that ls -ldn cannot examine (a
# fake ls; and a release's directory of 4096 bytes under a HOME of 4066): stopped, nothing
# removed; a release's directory others can write given chmod go-w first; what it set out to
# remove and cannot (a file of a release, a release's directory that is empty, a command)
# said, exit 1; a program that rm leaves keeps its command, which is named (a command is
# removed only after its program: never a program left without its command), and the next
# run removes the rest; with --version in any form, or X0NE_ENGINE_VERSION set: refused, nothing removed; under
# sh -f, and under a bash that starts with failglob or nullglob: every release removed all
# the same; the list of ~/.local/lib/x0ne that fails: nothing removed, exit 1; a file of
# the user's named by a line feed: kept, exit 0; what the clean-up cannot remove: named, the
# lock removed all the same, exit 1; a signal as a link or the work directory is made:
# nothing left; a lock that is there (refused, as an install is, the lock kept, the command
# that removes it printed for a shell to read as it is, under a HOME with a space; of what
# precedes the lock, the chmod go-w of ~/.local stays, and nothing under the lock is
# changed); a lock that rmdir leaves: said, exit 1, after an install and after an uninstall,
# which does not keep ~/.local/lib/x0ne for it, and the status of an error before it kept;
# a directory others can write given chmod go-w first;
# refused, removing nothing, under a directory that cannot be searched or read; as root,
# where unshare allows a mount, a release's directory that is a mount point (kept, and what
# it holds but the eight names). Then the .deb steps of docs/install.md and "Verify a
# release by hand", replayed with sh and bash: each in a directory of its own made by mktemp
# from a fixed name under /tmp (TMPDIR not read), stops at the first check that fails, a head
# or an awk that fails after a good line included, and at each of its three downloads whose
# curl ends in error once every authentic byte has come (a larger size announced, the
# connection closed), and at a file that reaches the size the block gives it (a signature
# file of that size, the good signature first, verifies), downloads the asset only once the signature
# and the list verify, and gives dpkg the .deb by its name in that directory. No block of the
# README or of docs/install.md copies a file or enters a directory named in it, and each
# curl of theirs starts with -q, is held to https, a size and a time, and each download that
# is then verified goes through head -c of that size. The README opens on a command that
# needs no install, gives the block that verifies install.sh against the release key, whole
# and shown, and sends to docs/install.md for the one-line command that does not, under the
# words that say what it trusts; no line of it is over 300 characters. Then the two commands
# of docs/install.md, the block the same bytes as the README's, replayed with sh and bash:
# the block that verifies comes first on that page, and installs; it stops before
# install.sh is requested or run on a list replaced, of another key or release, without its
# signature, answered without end (the file kept no larger than the size given), without
# curl, a head or an awk that fails, and at sha256sum on an install.sh replaced; and it
# stops, status not 0, nothing run after, at each of its three downloads whose curl ends in
# error once every authentic byte has come (a larger size announced, the connection closed),
# or whose head -c fails or cannot write, or whose file reaches the size the block gives it. The
# one-liner comes after it, under the words that say it trusts GitHub's HTTPS and not the
# release key: it fetches the install.sh of the tag install.sh's VERSION names (no branch)
# into a new file of its own (mktemp under /tmp, 0600), never into the current directory,
# reads no .curlrc, installs (the file it runs the release's, byte for byte), and fails,
# running nothing, without curl, on a 404, on an install.sh that comes empty, cut short or
# without end, on a curl that fails whatever the bytes it wrote (a script whole, that ends
# with the line an earlier command took for curl's success, included), on a head that fails
# or cannot write, and on a script of the size given or past it.
# The release key of install.sh and of docs/install.md is checked against its fingerprint,
# written below. docs/BRANCHING.md step 7, the maintainer's signature of SHA256SUMS, is
# replayed with the TEST key and a fake gh: the attestation refused, the list of another
# release, the draft's files replaced after the upload, a gh older than 2.102.0.
# Without the glibc loader (Alpine), of install.sh the refusal is tested, and --uninstall on a
# layout made by hand, with busybox's tools.
# Adapted from x0ne-Harness scripts/test-install-https-only.sh.
#
#   sh ci/tests/installer.sh            (ci/install-matrix.sh runs it in four distributions)
#
# ENGINE_ARCHIVE=<x0ne-engine-x86_64-unknown-linux-gnu.tar.gz> serves that archive (real
# binaries) as the good release, with PROXY_ARCHIVE=<x0ne-proxy-x86_64-unknown-linux-musl.tar.gz>,
# the real x0ne-proxy of that release: ENGINE_ARCHIVE without it fails here, in one line.
# PROXY_ARCHIVE alone serves the real x0ne-proxy beside the fake x0ne, which runs it.
# INSTALL_SH overrides the script under test. Needs curl,
# openssl, python3, tar, gzip, ssh-keygen, cmp. Writes only under a temporary directory: each
# case's HOME is there, and the variables of the installer's own environment are unset first;
# but the cases of the PATH hint, whose HOME must not be under /tmp, which is root's and
# sticky: theirs is a directory mktemp makes in HOME, removed at the end.
set -eu
# The installer's own variables, those of earlier installers included, never come from here.
unset X0NE_ENGINE_VERSION X0NE_ENGINE_RELEASES_URL X0NE_ENGINE_INSTALL_DIR X0NE_ENGINE_BINARIES_DIR
root=$(cd "$(dirname "$0")/../.." && pwd)
installer=${INSTALL_SH:-$root/install.sh}
readme=$root/docs/install.md
tmp=$(mktemp -d)
# By its physical path: the installer names HOME by its physical path (pwd -P).
tmp=$(cd "$tmp" && pwd -P)
# What the trap removes is set here, before the trap: $tmp, made above, and hint_home, empty
# until mktemp makes it (a value of the environment is never a directory of this run's).
hint_home=
# shellcheck disable=SC2317,SC2329 # reached through the EXIT trap
cleanup() {
    if [ -f "$tmp/pids" ]; then
        while read -r p; do kill "$p" 2>/dev/null || true; done <"$tmp/pids"
    fi
    rm -rf "$tmp"
    [ -z "$hint_home" ] || rm -rf "$hint_home"
}
trap cleanup EXIT
fail=0
n=0
ok() {
    n=$((n + 1))
    echo "ok    $*"
}
ko() {
    echo "FAIL  $*"
    fail=1
}

for tool in curl openssl python3 tar gzip ssh-keygen cmp; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "FAIL  $tool is not installed"
        exit 1
    }
done
# The signals this run was started with ignored, of the five the installer traps, as a
# program this shell runs inherits them through env and exec, the installer as any: SigIgn
# in the /proc/self/status of such a program, a mask in hex where signal n is bit n-1. That
# program is sed, which sets no signal (gawk ignores SIGPIPE in itself); and not this
# shell's own status: bash and busybox ash ignore SIGQUIT in themselves whatever they were
# started with, and give the programs they run the state they were started with. A
# non-interactive shell can neither trap nor reset a signal that was ignored on entry
# (POSIX, trap): the installer's trap 'exit 130' is not set for it, and a run sent that
# signal at a rename stops there by the rename's failure, exit 1. A runner may start its
# steps so (SIGPIPE, on GitHub's ubuntu-24.04). The cases that send one expect by that state
# (expect_signal); a mask that cannot be read fails the run, never taken for "none ignored".
sigign=$(sed -n 's/^SigIgn:[[:space:]]*//p' /proc/self/status 2>/dev/null) || sigign=
case $sigign in
    *[!0-9a-fA-F]*) sigign= ;;
    ????????*) ;;
    *) sigign= ;;
esac
if [ -z "$sigign" ]; then
    echo "FAIL  no SigIgn read from /proc/self/status: which of HUP INT QUIT PIPE TERM this run was started with ignored is not known, and the cases that send one expect by it"
    exit 1
fi
# Signals 1 to 32: the last 8 hex digits.
sigign_low=${sigign#"${sigign%????????}"}
# sig_of <hup|int|quit|pipe|term>: its name in s_name (HUP), its number on Linux in s_n.
sig_of() {
    case $1 in
        hup) s_name=HUP s_n=1 ;;
        int) s_name=INT s_n=2 ;;
        quit) s_name=QUIT s_n=3 ;;
        pipe) s_name=PIPE s_n=13 ;;
        term) s_name=TERM s_n=15 ;;
        *) echo "FAIL  sig_of: no signal $1" && exit 1 ;;
    esac
}
# ignored_on_entry <hup|int|quit|pipe|term>: true if this run was started with it ignored.
ignored_on_entry() {
    sig_of "$1"
    [ $(((0x$sigign_low >> (s_n - 1)) & 1)) = 1 ]
}
sig_ignored=
for s in hup int quit pipe term; do
    if ignored_on_entry "$s"; then sig_ignored="$sig_ignored SIG$s_name"; fi
done
[ -z "$sig_ignored" ] || echo "installer: started with$sig_ignored ignored (SigIgn $sigign), which the installer inherits and, by POSIX, cannot take: a case that sends one at a rename expects exit 1 for it, not 130, and one that sends it where the installer ignores the signals cannot tell"
# GNU env sets a signal to its default, or ignores it, for the program it runs (coreutils
# 8.31 or later): the cases that send one at a rename run in both states, whatever this run
# was started with. busybox env has neither option: the state this run was started with only.
sig_forced=
if env --default-signal=PIPE true >/dev/null 2>&1 && env --ignore-signal=PIPE true >/dev/null 2>&1; then sig_forced=1; fi
version=$(sed -n 's/^VERSION="\(.*\)"$/\1/p' "$installer")
repo=$(sed -n 's/^REPO="\(.*\)"$/\1/p' "$installer")
if [ -z "$version" ] || [ -z "$repo" ]; then
    echo "FAIL  no VERSION= or REPO= line in $installer"
    exit 1
fi
target=x86_64-unknown-linux-gnu
asset="x0ne-engine-$target.tar.gz"
bins="x0ne x0ne-engine x0ne-engine-cloud x0ne-engine-proxy"
links="x0ne x0ne-engine x0ne-engine-proxy"
docs="LICENSE LICENSING.md NOTICE THIRD_PARTY_LICENSES.html"
# x0ne-proxy's archive, in the same release and the same SHA256SUMS: its binary and the
# nine files ci/proxy-pack.sh packs with it, beside pins/: the last, proxy-pins.py, writes
# the pins of another image (x0ne-proxy's README, "The pins").
ptarget=x86_64-unknown-linux-musl
ptop="x0ne-proxy-$ptarget"
passet="$ptop.tar.gz"
pbin=x0ne-proxy
pdocs="README.md SECURITY.md LICENSE LICENSING.md NOTICE THIRD_PARTY_LICENSES.html RELEASE_NOTES.md pins.example.toml proxy-pins.py"
if [ -n "${ENGINE_ARCHIVE:-}" ] && [ -z "${PROXY_ARCHIVE:-}" ]; then
    echo "FAIL  ENGINE_ARCHIVE is given without PROXY_ARCHIVE: the real x0ne wants the real x0ne-proxy of its release beside it ($passet)"
    exit 1
fi
# The receipt an install leaves in a release's directory, which --uninstall goes by.
receipt=.x0ne-receipt
# The SHA-256 of the four binaries of the release v0.2.0-beta.8, as its archive holds them
# (the archive of SHA-256 2ff442da3887db5f61a0e33f0c189e8f89b766c6e0af15d69e681409b0377725 in
# that release's SHA256SUMS, signed by the release key): written here and read from no file
# under test. install.sh removes an install made by 0.2.0-beta.8 by them.
beta8_sums='6ee56ee62bccf624f62158beb98e4615a7a8f95569679a6b8870eef150568010  x0ne
715b9b4a1ff0bd4cfc45c18babc6c951d00dbf5b2206c8b0e8a99880bee0b577  x0ne-engine
161cd6099bad0460e7ad296507dab70616c3b9a2fd09f706d6817fb536897d2b  x0ne-engine-cloud
300c3501d38a01fab123597c8a97b1fac37acb08ed341533887e3a91e22bc18b  x0ne-engine-proxy'
if [ "$(sed -n '/^BETA8="/,/"$/p' "$installer" | sed -e 's/^BETA8="//' -e 's/"$//')" = "$(printf '%s\n' "$beta8_sums" && for l in $links; do printf '../lib/x0ne/bin/%s\n' "$l"; done)" ]; then
    ok "install.sh: what stands for the receipt of 0.2.0-beta.8 is the SHA-256 of that release's four binaries and the text of its three links"
else
    ko "install.sh: BETA8 is not the four SHA-256 of the binaries of v0.2.0-beta.8 and its three links"
fi
# install.sh packs what release.yml packs (checked below), no more and no less.
for want in "BINS=\"$bins\"" "DOCS=\"$docs\"" "LINKS=\"$links\"" "RECEIPT=\"$receipt\""; do
    grep -qxF -e "$want" "$installer" || ko "install.sh: no line $want"
done
# And of x0ne-proxy what ci/proxy-pack.sh packs: the archive's name, the binary, the nine
# files beside it (the eight it copies, each under its own name, and the release notes it
# writes), pins/.
packs_proxy=1
for want in "PTOP=\"$ptop\"" "PBIN=\"$pbin\"" "PDOCS=\"$pdocs\""; do
    grep -qxF -e "$want" "$installer" || packs_proxy=0
done
pp="$root/ci/proxy-pack.sh"
# shellcheck disable=SC2016 # the lines of ci/proxy-pack.sh, as they are written
for want in "TARGET=$ptarget" 'NAME=x0ne-proxy-$TARGET' \
    'PACKED=(x0ne-proxy/README.md x0ne-proxy/SECURITY.md x0ne-proxy/LICENSE x0ne-proxy/pins.example.toml x0ne-proxy/scripts/proxy-pins.py NOTICE LICENSING.md THIRD_PARTY_LICENSES.html)' \
    'for f in "${PACKED[@]}"; do own "$f"; install -m 644 "$src/$f" "$pack/"; done' \
    'install -m 755 "$bin" "$pack/x0ne-proxy"' '> "$pack/RELEASE_NOTES.md"' 'install -D -m 644 "$src/x0ne-proxy/$f" "$pack/$f"' \
    'archive "$work/pack" "$NAME" "$work/out/$NAME.tar.gz"'; do
    grep -qF -e "$want" "$pp" || packs_proxy=0
done
if [ "$packs_proxy" = 1 ]; then
    ok "install.sh takes of x0ne-proxy what ci/proxy-pack.sh packs: $passet, $pbin, the nine files beside it, pins/"
else
    ko "install.sh has no line PTOP=\"$ptop\", PBIN=\"$pbin\" or PDOCS=\"$pdocs\", or ci/proxy-pack.sh does not pack them so"
fi

# The release workflow makes the assets these cases fake, under these names.
wf="$root/.github/workflows/release.yml"
if [ -f "$wf" ]; then
    # shellcheck disable=SC2016 # literal workflow text
    for want in "TARGET: $target" 'name="x0ne-engine-${TARGET}"' 'tar --sort=name' \
        'cp out/x0ne out/x0ne-engine out/x0ne-engine-cloud out/x0ne-engine-proxy' \
        'LICENSE LICENSING.md NOTICE THIRD_PARTY_LICENSES.html "dist/${name}/"' \
        'dist/x0ne-engine_amd64.deb' 'cp install.sh dist/install.sh' 'SHA256SUMS' \
        'actions/attest-build-provenance@'; do
        grep -qF -e "$want" "$wf" || ko "release.yml: no \"$want\""
    done
    [ "$fail" = 1 ] || ok "release.yml makes $asset (the four binaries and four license files), x0ne-engine_amd64.deb, install.sh, SHA256SUMS, attested"
    # Its check of the assets gives the matrix both archives: the real x0ne wants the real
    # x0ne-proxy beside it, and ci/install-matrix.sh stops at ENGINE_ARCHIVE alone.
    # shellcheck disable=SC2016 # literal workflow text
    if grep -qF -e 'ENGINE_ARCHIVE: dist/x0ne-engine-${{ env.TARGET }}.tar.gz' "$wf" &&
        grep -qF -e "PROXY_ARCHIVE: dist/$passet" "$wf" && grep -qF -e "cp \"\$RUNNER_TEMP\"/x0ne-proxy/x0ne-proxy* dist/" "$wf"; then
        ok "release.yml gives install.sh's check the two archives of the release: ENGINE_ARCHIVE and PROXY_ARCHIVE ($passet, which its build puts in dist/)"
    else
        ko "release.yml: its check of the assets does not give ci/install-matrix.sh PROXY_ARCHIVE: dist/$passet with ENGINE_ARCHIVE"
    fi
    # Its "SHA256SUMS" step, replayed in a fake workspace with bash as on the runner: the
    # first line is the one install.sh wants for the tag, and sha256sum -c takes the list.
    if command -v bash >/dev/null 2>&1; then
        awk 'index($0, "- name: SHA256SUMS") { f = 1; next }
            f && /^ *run: \|/ { r = 1; next }
            r && /^ *- (name|uses):/ { exit }
            r { print }' "$wf" | sed 's/^          //' >"$tmp/sums-step.sh"
        mkdir -p "$tmp/ws/dist"
        for f in a.tar.gz b.deb c.cdx.json binaries.sha256 x0ne-proxy.sha256; do printf '%s\n' "$f" >"$tmp/ws/dist/$f"; done
        cp "$installer" "$tmp/ws/install.sh"
        rc=0
        (cd "$tmp/ws" && TAG="v$version" bash "$tmp/sums-step.sh") >"$tmp/sums-step.log" 2>&1 || rc=$?
        first=$(awk 'NR == 1' "$tmp/ws/dist/SHA256SUMS" 2>/dev/null || true)
        if [ "$rc" = 0 ] && [ "$first" = "# x0ne-Engine v$version" ] && grep -q '  install.sh$' "$tmp/ws/dist/SHA256SUMS"; then
            ok "release.yml: SHA256SUMS starts with \"$first\", sha256sum -c passes"
        else
            ko "release.yml: the SHA256SUMS step (exit $rc) wrote \"$first\", expected \"# x0ne-Engine v$version\""
            sed 's/^/      /' "$tmp/sums-step.log"
        fi
    fi
fi

# ── Keys: TEST keys, made here, removed with $tmp ────────────────────────────
mkdir "$tmp/keys"
for k in release other; do
    ssh-keygen -q -t ed25519 -N '' -C "TEST $k key, ci/tests/installer.sh" -f "$tmp/keys/$k"
done
allowed=$(sed -n "s/^ALLOWED_SIGNER='\(.*\)'\$/\1/p" "$installer")
real_key=$(printf '%s\n' "$allowed" | sed -n 's|.* ssh-ed25519 \([A-Za-z0-9+/=]*\)$|\1|p')
test_key=$(cut -d ' ' -f 2 "$tmp/keys/release.pub")
other_key=$(cut -d ' ' -f 2 "$tmp/keys/other.pub")
[ -n "$real_key" ] || {
    echo "FAIL  no ALLOWED_SIGNER='... ssh-ed25519 <key>' line in $installer"
    exit 1
}

# block <file> <text>: the first ```sh block of <file> that contains <text>, without the
# indentation of its opening fence (a block in a list item).
block() {
    awk -v w="$2" '
        !inb && /^ *```sh$/ { inb = 1; ind = index($0, "`") - 1; b = ""; next }
        inb && /^ *```$/ { inb = 0; if (index(b, w)) { printf "%s", b; found = 1; exit } next }
        inb { b = b substr($0, ind + 1) "\n" }
        END { exit !found }' "$1"
}
# sized <block file> <n>: each of its <n> download lines (curl ... | head -c <size> > <file>)
# is followed, after the line that reads rc, by a line that stops the block, with a message,
# unless the file is smaller than that size.
# shellcheck disable=SC2317 # called through check
sized() {
    awk -v n="$2" '
        /(^|[^A-Za-z0-9_.-])curl / { c = $0; sub(/.* head -c /, "", c); sub(/ .*/, "", c); want = NR + 2; dl++; next }
        NR == want { if ($0 ~ /^ *test "[$][(]wc -c < [^ ]+[)]" -lt [0-9]+ [|][|] [{] echo "[^"]*" >&2; exit 1; [}]$/ && index($0, "\" -lt " c " ||")) sz++ }
        END { exit !(dl == n && sz == n) }' "$1"
}
readme_blocks=1
if ! block "$readme" 'dpkg -i' >"$tmp/deb.block" || ! block "$readme" 'verified: ' >"$tmp/hand.block"; then
    ko "docs/install.md: no sh block with dpkg -i, or none with \"verified: \""
    readme_blocks=0
fi

# The release key against its fingerprint, written here and read from no file under test:
# a wrong key copied alike into install.sh and docs/install.md fails.
release_fp='SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE'
# fingerprint <allowed_signers line>: what ssh-keygen -lf computes for its ssh-ed25519 key.
fingerprint() {
    printf '%s\n' "$1" | sed -n 's|.* \(ssh-ed25519 [A-Za-z0-9+/=]*\)$|\1|p' >"$tmp/fp.pub"
    ssh-keygen -lf "$tmp/fp.pub" 2>/dev/null | awk '{ print $2 }'
}
fp=$(fingerprint "$allowed")
if [ "$fp" = "$release_fp" ]; then
    ok "install.sh: the key of ALLOWED_SIGNER is $fp (ssh-keygen -lf)"
else
    ko "install.sh: the key of ALLOWED_SIGNER is ${fp:-unreadable}, not $release_fp"
fi
if [ "$readme_blocks" = 1 ]; then
    for b in deb hand; do
        line=$(sed -n "s/^ *echo '\(.*\)' > allowed_signers\$/\1/p" "$tmp/$b.block")
        fp=
        [ "$(printf '%s\n' "$line" | grep -c .)" != 1 ] || fp=$(fingerprint "$line")
        if [ "$fp" = "$release_fp" ]; then
            ok "docs/install.md, $b block: the key of allowed_signers is $fp (ssh-keygen -lf)"
        else
            ko "docs/install.md, $b block: not one allowed_signers line with the key $release_fp (got ${fp:-none})"
        fi
    done
fi
for f in "$installer" "$readme"; do
    if grep -qF -e "$release_fp" "$f"; then ok "${f##*/} names $release_fp"; else ko "${f##*/} does not name $release_fp"; fi
done

# The installer under test, in two copies. install-shipped.sh: install.sh with the TEST key in
# place of the release key, nothing else. install.sh: the same, with its second line, which
# sets PATH to the system's directories, made a line that does nothing: there the cases give
# it the fakes of a PATH of theirs. The cases that hold the script to its own PATH run the first.
sed "s|$real_key|$test_key|g" "$installer" >"$tmp/install-shipped.sh"
if [ "$(grep -c -F -e "$real_key" "$installer")" = 1 ] && ! grep -q -F -e "$real_key" "$tmp/install-shipped.sh" &&
    [ "$(grep -v '^ALLOWED_SIGNER=' "$installer" | cksum)" = "$(grep -v '^ALLOWED_SIGNER=' "$tmp/install-shipped.sh" | cksum)" ]; then
    ok "install.sh under test: its one release key line, with a TEST key"
else
    echo "FAIL  install.sh: the release key is not on exactly one ALLOWED_SIGNER line"
    exit 1
fi
sys_path='PATH=/usr/sbin:/usr/bin:/sbin:/bin'
if [ "$(sed -n 2p "$installer")" = "$sys_path" ]; then
    sed "2s|^$sys_path\$|: TEST copy, the PATH the case gives is kept|" "$tmp/install-shipped.sh" >"$tmp/install.sh"
else
    cp "$tmp/install-shipped.sh" "$tmp/install.sh"
fi
# The lines that differ, counted by awk (busybox diff writes another format).
if [ "$(awk 'NR == FNR { a[FNR] = $0; n = FNR; next } { m = FNR; if (a[FNR] != $0) d++ } END { print (n == m) ? d + 0 : -1 }' "$tmp/install-shipped.sh" "$tmp/install.sh")" = 1 ]; then
    ok "install.sh: line 2 is $sys_path; the copy the fakes run differs by that line alone"
else
    ko "install.sh: line 2 is not $sys_path"
fi
under_test=$installer
shipped=$tmp/install-shipped.sh
installer=$tmp/install.sh

# ── install.sh: the programs it runs, what it reads, what it removes ─────────
# install.sh sets PATH to /usr/sbin:/usr/bin:/sbin:/bin on its second line, before anything
# runs, and never reads the PATH it was given: a directory of that PATH could be one another
# account can write. It never reads TMPDIR (unset on its fourth line), runs no mktemp, and no
# cd but the one, in a subshell, that resolves HOME as the system does (cd -P, then pwd -P),
# and the one, in a subshell too, from which find looks at what ~/.local/lib/x0ne holds (/).
# Of its environment it reads HOME, in the function home_dirs alone, X0NE_ENGINE_VERSION and
# X0NE_ENGINE_RELEASES_URL: every other variable in capitals it reads, it sets itself, so no
# variable but HOME says where it writes. WORK is set only after the mkdir that makes its
# directory and the check that it is private. No rm has -r: what is removed is named. No file
# is copied: there is no cp, and the two mv of put_in_place each rename the link ln just made
# (LINK_NEW) onto its name, in the directory it was made in. No pattern is expanded: set -euf,
# and no for list holds one (what a directory holds is listed by ls, whose status is checked).
# Three traps and no other: the clean-up at EXIT with the status the script ends with; the
# five signals ignored, then taken again (exit 130), in pairs; and ignored by the clean-up
# from its first command. The clean-up moves, copies and links nothing. No getent and no
# getfacl: no group's members are counted, no ACL read.
# misnamed <file>: one line for each line of <file> that breaks it, and for what is
# missing; nothing when the file holds. Comment lines are not read. The file is read twice:
# first for the variables in capitals it sets.
misnamed() {
    awk '
        NR == FNR {
            if ($0 !~ /^[ \t]*#/) {
                line = $0
                while (match(line, /(^|[^A-Za-z0-9_])[A-Z][A-Z0-9_]*=/)) {
                    v = substr(line, RSTART, RLENGTH - 1)
                    sub(/^[^A-Z]/, "", v)
                    own[v] = 1
                    line = substr(line, RSTART + RLENGTH)
                }
            }
            next
        }
        FNR == 2 { if ($0 != "PATH=/usr/sbin:/usr/bin:/sbin:/bin") print "2: line 2 does not set PATH=/usr/sbin:/usr/bin:/sbin:/bin: " $0; next }
        FNR == 3 { if ($0 != "export PATH") print "3: line 3 is not export PATH: " $0; next }
        FNR == 4 { if ($0 != "unset TMPDIR CDPATH TAR_OPTIONS GZIP POSIXLY_CORRECT") print "4: line 4 is not unset TMPDIR CDPATH TAR_OPTIONS GZIP POSIXLY_CORRECT: " $0; next }
        /^[ \t]*#/ { next }
        /^[a-z_]+\(\) [{(]/ { fn = $1; sub(/\(\).*/, "", fn); fnk = -1 }
        /^}/ { fn = "" }
        { code = $0; sub(/^[ \t]+/, "", code) }
        NF { fnk++ }
        # No pattern is expanded: set -euf, once, and no for list that holds one.
        code == "set -euf" { nof++ }
        /(^|[ \t;])for [A-Za-z_]+ in [^;]*(\*|\?|\[)/ { print FNR ": a for list with a pattern (one that matches nothing, or cannot be read, says nothing): " $0 }
        # No list is read in a loop: a read that fails would end it as the end of the list does.
        /(^|[ \t;])while [^;]*(^|[^A-Za-z0-9_])read / { print FNR ": a list read in a loop (a read that fails ends it as the end of the list does): " $0 }
        # --uninstall removes what its plan holds, made before anything is removed, and nothing
        # else: its two rm are of a name of the plan; the receipt and the directory go in gone.
        fn == "uninstall" && /(^|[^A-Za-z0-9_])(rm|rmdir) / {
            if (code == "f:*) rm -f -- \"${LIB}/${t}\" || FAILED=\"${FAILED}${NL}  ${LIB}/${t}\" stay=\"${stay} ${t}\" ;;" || code == "*) if rm -f -- \"${BIN}/${t#*/}\"; then say \"Removed ${BIN}/${t#*/}\"; else FAILED=\"${FAILED}${NL}  ${BIN}/${t#*/}\" stay=\"${stay} ${t%/*}/\"; fi ;;") planned++
            else print FNR ": uninstall removes what its plan does not hold: " $0
        }
        # The plan is run in one loop, the files first, then the commands, then the directories:
        # a command is removed only after the program it leads to.
        fn == "uninstall" && /(^|[ \t;])for p in / {
            if (code == "for p in $files $cmds $dirs; do") order++
            else print FNR ": uninstall does not run its plan the files first, then the commands, then the directories: " $0
        }
        # The traps: the clean-up with the status the script ends with; the signals ignored
        # (\047 is a single quote), then taken again, in pairs; the clean-up ignores them from
        # its first command on, and for good.
        /(^|[^A-Za-z0-9_])trap / {
            if (code == "trap \047\047 HUP INT QUIT PIPE TERM") off++
            else if (code == "trap \047exit 130\047 HUP INT QUIT PIPE TERM") on++
            else if (code == "trap \047cleanup \"$?\"\047 EXIT" && fn == "main") exits++
            else print FNR ": a trap that is not one of the three this script sets: " $0
        }
        fn == "cleanup" && fnk == 1 && code != "trap \047\047 HUP INT QUIT PIPE TERM" { print FNR ": the clean-up does not start by ignoring the signals: " $0 }
        # A link is told before what it leads to is looked at: -L before -e.
        { i = index(code, "-e \""); j = index(code, "-L \""); if (i && j && i < j) print FNR ": -e before -L: " $0 }
        # The hint prints the words export PATH="<dir>:$PATH", and reads nothing.
        code == "say \"  export PATH=\\\"${BIN}:\\$PATH\\\"\"" { hint++; next }
        /(^|[^A-Za-z0-9_])PATH=/ { print FNR ": PATH is set again: " $0 }
        /TMPDIR/ { print FNR ": TMPDIR is named: " $0 }
        # The one cd: HOME resolved as the system resolves it, in a subshell.
        code == "H=$(cd -P -- \"$HOME\" 2>/dev/null && pwd -P && echo .) ||" && fn == "home_dirs" { resolved++ }
        # And the one more, in a subshell too: find run from /, where it can come back; what it
        # compares each name with reaches the sh it runs through the environment (BIN_AT),
        # never as an argument, in which find would put the name wherever it holds {}.
        code == "same=$(cd / && BIN_AT=$BIN find \"$LIB\" -maxdepth 1 ! -type l -exec sh -c \047[ \"$1\" -ef \"$BIN_AT\" ]\047 sh {} \\; -print 2>&1) ||" && fn == "apart" { found++ }
        # Run before anything is written, and again once the directories are held.
        code == "! plain \"$LIB\" || apart" && fn == "home_dirs" { apart_first++ }
        code == "[ -z \"$LIB_OK\" ] || apart" && fn == "home_dirs" { apart_held++ }
        /(^|[^A-Za-z0-9_.-])(mktemp|cd)([^A-Za-z0-9_-]|$)/ && fn != "home_dirs" && fn != "apart" { print FNR ": mktemp or cd is run: " $0 }
        /(^|[^A-Za-z0-9_.-])(mktemp|cd)([^A-Za-z0-9_-]|$)/ && (fn == "home_dirs" || fn == "apart") && code != "H=$(cd -P -- \"$HOME\" 2>/dev/null && pwd -P && echo .) ||" &&
            code != "same=$(cd / && BIN_AT=$BIN find \"$LIB\" -maxdepth 1 ! -type l -exec sh -c \047[ \"$1\" -ef \"$BIN_AT\" ]\047 sh {} \\; -print 2>&1) ||" {
            print FNR ": mktemp or cd is run: " $0
        }
        /(^|[^A-Za-z0-9_])(getent|getfacl)([^A-Za-z0-9_]|$)/ { print FNR ": a group or an ACL is read (getent, getfacl): " $0 }
        fn == "cleanup" && /(^|[^A-Za-z0-9_])(mv|cp|ln) / { print FNR ": the clean-up moves, copies or links: " $0 }
        # No file is copied: no cp, and each mv renames the link just made (LINK_NEW, in the
        # directory of its final name) onto that name, in put_in_place alone.
        /(^|[^A-Za-z0-9_])cp / { print FNR ": a file is copied (cp): " $0 }
        /(^|[^A-Za-z0-9_])mv / && code != "need curl timeout tar gzip head wc awk mv ln sha256sum ssh-keygen" {
            if (fn == "put_in_place" && (code == "mv -fT -- \"$LINK_NEW\" \"${v}/${f}\" ||" || code == "mv -fT -- \"$LINK_NEW\" \"${BIN}/${n}\" ||")) renames++
            else print FNR ": a mv that is not of the link just made onto its name: " $0
        }
        {
            line = $0
            while (match(line, /(^|[^\\])[$][{]?[A-Z][A-Z0-9_]*/)) {
                v = substr(line, RSTART, RLENGTH)
                sub(/^[^$]*[$][{]?/, "", v)
                line = substr(line, RSTART + RLENGTH)
                if (v == "PATH") print FNR ": the PATH given is read: " $0
                else if (v == "HOME") { if (fn != "home_dirs") print FNR ": HOME is read outside home_dirs: " $0 }
                else if (v != "X0NE_ENGINE_VERSION" && v != "X0NE_ENGINE_RELEASES_URL" && !(v in own))
                    print FNR ": " v " is read from the environment: " $0
            }
        }
        # WORK: empty at first; then the directory mkdir made, six lines up, once the lines
        # between have seen it private (if ! private; then rmdir; die; fi).
        /(^|[^A-Za-z0-9_])WORK=/ {
            if (code == "WORK=") inits++
            else if (code != "WORK=${LIB}/.install.$$" || prev[1] != "fi" ||
                prev[4] != "if ! private \"${LIB}/.install.$$\"; then" || prev[6] != "mkdir -m 0700 -- \"${LIB}/.install.$$\" ||")
                print FNR ": WORK is set where mkdir did not just make its directory, seen private: " $0
            else made++
        }
        /(^|[^A-Za-z0-9_])rm +(-[A-Za-z-]+ +)*-[A-Za-z]*[rR]/ || /(^|[^A-Za-z0-9_])rm +(-[A-Za-z-]+ +)*--recursive/ {
            print FNR ": a directory is removed whole (rm -r): " $0
        }
        { for (i = 6; i > 1; i--) prev[i] = prev[i - 1]; prev[1] = code }
        END {
            if (hint != 1) print "end: not one line that prints export PATH=\"${BIN}:$PATH\" (" hint + 0 ")"
            if (inits != 1 || made != 1) print "end: WORK is not set once empty and once after its mkdir and its check (" inits + 0 ", " made + 0 ")"
            if (resolved != 1) print "end: HOME is not resolved once by cd -P and pwd -P (" resolved + 0 ")"
            if (found != 1) print "end: not one find of what ~/.local/lib/x0ne holds, run from / (" found + 0 ")"
            if (apart_first != 1 || apart_held != 1) print "end: home_dirs does not run apart once before it writes and once on the directories it holds (" apart_first + 0 ", " apart_held + 0 ")"
            if (renames != 2) print "end: not the two renames of put_in_place, each of the link just made (" renames + 0 ")"
            if (nof != 1) print "end: not one line set -euf (" nof + 0 ")"
            if (planned != 2) print "end: not the two rm of uninstall, each of a name of its plan (" planned + 0 ")"
            if (order != 1) print "end: not one loop of uninstall over its plan, the files, then the commands, then the directories (" order + 0 ")"
            if (exits != 1) print "end: not one trap of the clean-up with the status, in main (" exits + 0 ")"
            if (off != on + 1) print "end: the signals are not ignored and taken again in pairs, and once more in the clean-up (" off + 0 ", " on + 0 ")"
        }' "$1" "$1"
}
v=$(misnamed "$shipped")
if [ -z "$v" ]; then
    ok "install.sh: PATH set on line 2 and never read; TMPDIR unset and never read; no mktemp, no cd but the one that resolves HOME; of the environment HOME (in home_dirs), X0NE_ENGINE_VERSION and X0NE_ENGINE_RELEASES_URL alone; WORK set only after its mkdir and its check; no rm -r; no cp, no mv but of the link just made onto its name; no pattern expanded (set -euf, no for list with one), no list read in a loop; --uninstall removing the names of its plan alone, the files, then the commands, then the directories; the three traps, the clean-up ignoring the signals from its first command; a clean-up that moves nothing; no getent, no getfacl"
else
    ko "install.sh breaks its structure:"
    printf '%s\n' "$v" | sed 's/^/      /'
fi
# The check itself, on copies of install.sh that each break it once, as a later change could.
# planted <label> <old line> <new line>: the copy with that one line replaced (the old line
# must be there once, and the copy must differ: the two lines reach awk through its
# environment, where no backslash is read as an escape); the check must report it.
planted() {
    if [ "$(grep -cxF -e "$2" "$shipped")" != 1 ]; then
        ko "structure check, $1: the line to replace is not in install.sh once: $2"
        return
    fi
    OLD=$2 NEW=$3 awk '$0 == ENVIRON["OLD"] { print ENVIRON["NEW"]; next } { print }' "$shipped" >"$tmp/planted-$1.sh"
    if cmp -s "$shipped" "$tmp/planted-$1.sh"; then
        ko "structure check, $1: the copy is install.sh itself: the line was not replaced"
        return
    fi
    if [ -n "$(misnamed "$tmp/planted-$1.sh")" ]; then
        ok "structure check, $1: reported ($(misnamed "$tmp/planted-$1.sh" | head -n 1 | cut -c1-90))"
    else
        ko "structure check, $1: not reported"
    fi
}
# shellcheck disable=SC2016 # the lines of install.sh, as they are written
{
planted path-appended 'PATH=/usr/sbin:/usr/bin:/sbin:/bin' 'PATH=/usr/sbin:/usr/bin:/sbin:/bin:$PATH'
planted tmpdir-kept 'unset TMPDIR CDPATH TAR_OPTIONS GZIP POSIXLY_CORRECT' 'unset CDPATH TAR_OPTIONS GZIP POSIXLY_CORRECT'
planted tar-options-kept 'unset TMPDIR CDPATH TAR_OPTIONS GZIP POSIXLY_CORRECT' 'unset TMPDIR CDPATH'
planted e-before-l '        [ -L "$1" ] || [ -e "$1" ] || die "cannot make $1 (${why}). ${NOTHING}"' '        [ -e "$1" ] || [ -L "$1" ] || die "cannot make $1 (${why}). ${NOTHING}"'
planted path-read 'set -euf' 'set -euf; say "$PATH" >/dev/null'
planted patterns 'set -euf' 'set -eu'
planted glob '    for n in bin $RELS; do' '    for n in "$LIB"/v*; do'
planted read-loop '    for n in $HELD; do ! tag_ok "$n" || RELS="${RELS} ${n}"; done' '    while IFS= read -r n; do ! tag_ok "$n" || RELS="${RELS} ${n}"; done <"$LIB/list"'
planted unplanned-rm '            there "${d}/${f}" || continue' '            rm -f -- "${d}/${f}" || continue'
planted unplanned-rmdir '        [ -z "$whole" ] || dirs="${dirs} d:${n}"' '        [ -z "$whole" ] || rmdir -- "$d"'
planted exit-status '    trap '"'"'cleanup "$?"'"'"' EXIT' '    trap cleanup EXIT'
planted signals-left-ignored '    WORK=${LIB}/.install.$$' '    WORK=${LIB}/.install.$$; trap "" HUP INT QUIT PIPE TERM'
planted tmpdir-read '    WORK=${LIB}/.install.$$' '    WORK=${TMPDIR:-${LIB}}/.install.$$'
planted cd '    ME=$(id -u)' '    ME=$(id -u); cd /'
planted find-from-cwd '    same=$(cd / && BIN_AT=$BIN find "$LIB" -maxdepth 1 ! -type l -exec sh -c '"'"'[ "$1" -ef "$BIN_AT" ]'"'"' sh {} \; -print 2>&1) ||' '    same=$(BIN_AT=$BIN find "$LIB" -maxdepth 1 ! -type l -exec sh -c '"'"'[ "$1" -ef "$BIN_AT" ]'"'"' sh {} \; -print 2>&1) ||'
planted apart-late '        ! plain "$LIB" || apart' '        :'
planted apart-unheld '    [ -z "$LIB_OK" ] || apart' '    :'
planted cd-logical '    H=$(cd -P -- "$HOME" 2>/dev/null && pwd -P && echo .) ||' '    H=$(cd -- "$HOME" 2>/dev/null && pwd && echo .) ||'
planted mktemp '    ME=$(id -u)' '    ME=$(id -u); w=$(mktemp -d)'
planted home-elsewhere '    ME=$(id -u)' '    ME=$(id -u); H=$HOME'
planted install-dir '    BIN=$H/.local/bin' '    BIN=${X0NE_ENGINE_INSTALL_DIR:-$H/.local/bin}'
planted binaries-dir '    LIB=$H/.local/lib/x0ne' '    LIB=${X0NE_ENGINE_BINARIES_DIR:-$H/.local/lib/x0ne}'
planted xdg '    LIB=$H/.local/lib/x0ne' '    LIB=${XDG_DATA_HOME:-$H/.local}/lib/x0ne'
planted work-unmade '    WORK=${LIB}/.install.$$' '    WORK=${LIB}/.install'
planted work-unchecked '    if ! private "${LIB}/.install.$$"; then' '    WORK=${LIB}/.install.$$; if ! private "$WORK"; then'
planted rm-lib '    [ -z "$LIB_OK" ] || gone "$LIB"' '    [ -z "$LIB_OK" ] || rm -rf -- "$LIB"'
planted rm-release '            f:*) rm -f -- "${LIB}/${t}" || FAILED="${FAILED}${NL}  ${LIB}/${t}" stay="${stay} ${t}" ;;' '            f:*) rm -rf -- "${LIB}/${t%/*}" || FAILED="${FAILED}${NL}  ${LIB}/${t}" stay="${stay} ${t}" ;;'
planted commands-first '    for p in $files $cmds $dirs; do' '    for p in $cmds $files $dirs; do'
planted rm-work '        [ ! -d "${WORK}/${TOP}" ] || rm_release "${WORK}/${TOP}" || FAILED="${FAILED}${NL}  ${WORK}/${TOP} (${why})"' '        rm -f -r -- "$WORK"'
planted cleanup-moves '        [ ! -d "${WORK}/${TOP}" ] || rm_release "${WORK}/${TOP}" || FAILED="${FAILED}${NL}  ${WORK}/${TOP} (${why})"' '        mv -T -- "${WORK}/${TOP}" "${LIB}/${TAG}" || :'
planted getent '    ME=$(id -u)' '    ME=$(id -u); getent group >/dev/null'
planted copy '        why=$(ln -T -- "$from" "${into}/.x0ne-new.$$" 2>&1) ||' '        why=$(cp -- "$from" "${into}/.x0ne-new.$$" 2>&1) ||'
planted rm-proxy-work '        [ ! -d "${WORK}/${PTOP}" ] || rm_proxy "${WORK}/${PTOP}" || FAILED="${FAILED}${NL}  ${WORK}/${PTOP} (${why})"' '        rm -f -r -- "${WORK}/${PTOP}"'
planted unplanned-rmdir-proxy '        dirs="${dirs}${SUB4}${SUB3}${SUB2}${SUB1}"' '        rmdir -- "${d}/proxy"'
planted proxy-renamed-across '        LINK_NEW=${into}/.x0ne-new.$$' '        LINK_NEW=${into}/.x0ne-new.$$; mv -fT -- "$LINK_NEW" "${v}/.x0ne-new.$$"'
planted rename-from-work '        mv -fT -- "$LINK_NEW" "${v}/${f}" ||' '        mv -fT -- "${WORK}/${TOP}/${f}" "${v}/${f}" ||'
}

# ── Fake releases ────────────────────────────────────────────────────────────
# archive <file> <marker> [<x0ne-engine body>] [flat|noproxy|nox0ne]: scripts that print
# "<name> <marker>", and the four license files, in x0ne-engine-<target>/ as the release
# workflow packs them. A release that installs has a marker that starts with its version:
# the installer wants the line "x0ne-engine <version>" of the new x0ne --version. Its x0ne,
# as the real one, answers --help alone, and runs the x0ne-engine next to its real file with
# its arguments; for --version, after its own line and that of x0ne-engine, it prints what the
# x0ne-proxy next to it prints, or "x0ne-proxy: not installed" when none is there. Beside
# <file>, x0ne-proxy's archive of that release (parchive), which a case replaces at will.
archive() {
    d="$tmp/pack/x0ne-engine-$target"
    rm -rf "$tmp/pack"
    mkdir -p "$d"
    for b in $bins; do
        printf '#!/bin/sh\necho "%s %s"\n' "$b" "$2" >"$d/$b"
        chmod 0755 "$d/$b"
    done
    # shellcheck disable=SC2016 # the fake's own text
    printf '#!/bin/sh\nd=$(dirname "$(readlink -f "$0")")\ncase "${1:-}" in\n--help) echo "x0ne %s: help"; exit 0 ;;\n--version)\n    echo "x0ne %s"\n    "$d/x0ne-engine" "$@" || exit\n    if [ -f "$d/x0ne-proxy" ]; then "$d/x0ne-proxy" --version || echo "x0ne-proxy: refused (TEST: it did not run)"; else echo "x0ne-proxy: not installed"; fi\n    exit 0 ;;\nesac\nexec "$d/x0ne-engine" "$@"\n' "$2" "$2" >"$d/x0ne"
    for f in $docs; do printf 'TEST %s %s\n' "$f" "$2" >"$d/$f"; done
    chmod 0644 "$d"/[A-Z]*
    [ -z "${3:-}" ] || printf '#!/bin/sh\n%s\n' "$3" >"$d/x0ne-engine"
    case "${4:-}" in
        flat) tar -czf "$1" -C "$d" . ;;
        noproxy) rm "$d/x0ne-engine-proxy" && tar -czf "$1" -C "$tmp/pack" "x0ne-engine-$target" ;;
        nox0ne) rm "$d/x0ne" && tar -czf "$1" -C "$tmp/pack" "x0ne-engine-$target" ;;
        *) tar -czf "$1" -C "$tmp/pack" "x0ne-engine-$target" ;;
    esac
    parchive "${1%/*}/$passet" "$2"
}
# parchive <file> <marker> [<kind> [<what x0ne-proxy --version prints>]]: x0ne-proxy's archive
# of a release, written entry by entry (python3's tarfile) in the order of the names:
# x0ne-proxy-<ptarget>/, its binary (a script that prints "x0ne-proxy <version>": the first
# word of <marker> when that starts with a digit, else this script's version), the nine
# files packed with it, and pins/: two images, each its pins.toml, the first a model (its
# reference, the signature and the proof of it). With <kind>, one thing the installer must
# not take as it is. In place of a file under pins/: symlink (a link to /etc/hostname),
# hardlink (to the binary), fifo. In place of the binary: dirbin (a directory entry under
# that very name, no final slash), nobin (no entry). One of the nine less: notool (no
# proxy-pins.py). One more entry: extra (at the top),
# dotdot (../escape), absolute (/escape), deep (a fourth name under pins/), hidden (a name
# that starts with a dot), dup (README.md a second time), emptydir (a directory under pins/
# with no file), fileanddir (a file under pins/ and another under that name), many (1100
# files, past the 1024 entries). One less: notoml (no pins.toml), notop (no entry for the top
# directory). dotslash: every name after ./. Installed, the mode or owner not kept: modes
# (the binary 4755, the other files 0666, the directories 0777, every entry of uid 4242),
# dirs000 (the directories under pins/ of mode 0000).
parchive() {
    pv=${2%% *}
    case $pv in
        [0-9]*) ;;
        *) pv=$version ;;
    esac
    python3 -I - "$1" "$ptop" "$2" "${3:-}" "${4:-x0ne-proxy $pv}" "$pdocs" <<'PY'
import io, sys, tarfile
out, top, marker, kind, says, docs = sys.argv[1:7]
uid = 4242 if kind == "modes" else 0
pre = "./" if kind == "dotslash" else ""
def info(name, typ=tarfile.REGTYPE, mode=0o644):
    i = tarfile.TarInfo(name)
    i.type, i.mode, i.uid, i.gid, i.mtime = typ, mode, uid, uid, 0
    return i
files = {"x0ne-proxy": ("#!/bin/sh\n# TEST x0ne-proxy %s\necho \"%s\"\n" % (marker, says)).encode()}
for d in docs.split():
    files[d] = ("TEST %s %s\n" % (d, marker)).encode()
a, b = "pins/x0ne-cvm-0.0.1", "pins/x0ne-cvm-0.0.2"
for n in (a + "/pins.toml", a + "/model_a/reference.json", a + "/model_a/reference.json.sig",
          a + "/model_a/reference.json.tlog-proof", b + "/pins.toml"):
    files[n] = ("TEST %s %s\n" % (n, marker)).encode()
dirs = ["pins", a, a + "/model_a", b]
special = {}
if kind == "nobin":
    del files["x0ne-proxy"]
if kind == "notool":
    del files["proxy-pins.py"]
if kind == "notoml":
    del files[a + "/pins.toml"], files[b + "/pins.toml"]
    dirs.remove(b)
if kind == "extra":
    files["extra"] = b"TEST extra\n"
if kind == "deep":
    files[a + "/model_a/sub/file"] = b"TEST deep\n"
if kind == "hidden":
    files[a + "/.hidden"] = b"TEST hidden\n"
if kind == "emptydir":
    dirs.append("pins/x0ne-cvm-0.0.9")
if kind == "fileanddir":
    files[b + "/both"] = b"TEST both\n"
    files[b + "/both/file"] = b"TEST under\n"
if kind == "many":
    for i in range(1100):
        files[a + "/model_a/f%04d" % i] = b"x\n"
if kind == "symlink":
    special[b + "/pins.toml"] = (tarfile.SYMTYPE, "/etc/hostname")
if kind == "hardlink":
    special[a + "/model_a/reference.json.sig"] = (tarfile.LNKTYPE, top + "/x0ne-proxy")
if kind == "fifo":
    special[a + "/model_a/reference.json.sig"] = (tarfile.FIFOTYPE, "")
entries = sorted([(d + "/", None) for d in dirs] + list(files.items()), key=lambda e: e[0])
with tarfile.open(out, "w:gz", format=tarfile.GNU_FORMAT) as t:
    if kind != "notop":
        t.addfile(info(pre + top + "/", tarfile.DIRTYPE, 0o755))
    for name, data in entries:
        full = pre + top + "/" + name
        if data is None:
            t.addfile(info(full, tarfile.DIRTYPE, {"modes": 0o777, "dirs000": 0}.get(kind, 0o755)))
            continue
        if name in special:
            i = info(full, special[name][0])
            i.linkname = special[name][1]
            t.addfile(i)
            continue
        if name == "x0ne-proxy" and kind == "dirbin":
            # As crafted's dirproxy: the header of a regular file, its type made a directory's.
            h = bytearray(info(full).tobuf(tarfile.GNU_FORMAT))
            h[156:157] = b"5"
            h[148:156] = b" " * 8
            h[148:156] = ("%06o\0 " % sum(h)).encode()
            t.fileobj.write(bytes(h))
            t.offset += len(h)
            continue
        mode = 0o755 if name == "x0ne-proxy" else 0o644
        if kind == "modes":
            mode = 0o4755 if name == "x0ne-proxy" else 0o666
        i = info(full, mode=mode)
        i.size = len(data)
        t.addfile(i, io.BytesIO(data))
        if kind == "dup" and name == "README.md":
            i = info(full)
            i.size = 4
            t.addfile(i, io.BytesIO(b"dup\n"))
    extra = {"dotdot": "../escape", "absolute": "/escape"}.get(kind)
    if extra:
        i = info(extra)
        i.size = 12
        t.addfile(i, io.BytesIO(b"TEST escape\n"))
PY
}
# preceipt_of <x0ne-proxy's archive>: the lines an install of it adds to the receipt: the
# SHA-256 and the name of its binary (x0ne-proxy), of each of the nine files packed with it
# (proxy/<name>, in the order of install.sh's PDOCS), then of each file under pins/
# (proxy/pins/..., in the order of the archive).
preceipt_of() {
    python3 -I - "$1" "$ptop" "$pdocs" <<'PY'
import hashlib, sys, tarfile
arc, top, docs = sys.argv[1:4]
with tarfile.open(arc) as t:
    sums = [(m.name, hashlib.sha256(t.extractfile(m).read()).hexdigest()) for m in t.getmembers() if m.isreg()]
by = dict(sums)
print("%s  x0ne-proxy" % by[top + "/x0ne-proxy"])
for d in docs.split():
    print("%s  proxy/%s" % (by[top + "/" + d], d))
for name, s in sums:
    if name.startswith(top + "/pins/"):
        print("%s  proxy/%s" % (s, name[len(top) + 1:]))
PY
}
# proxy_same <release's directory> <x0ne-proxy's archive>: that directory holds x0ne-proxy,
# the archive's binary, of mode 0755, and under proxy/ every other file of the archive at
# the same path, byte for byte, of mode 0644, each a regular file with one name (no link
# left to the work directory), under directories of mode 0755 that are no links, and nothing
# else; all of it of whoever runs this. Says the first thing that is not so.
# shellcheck disable=SC2317 # called through check too
proxy_same() {
    python3 -I - "$1" "$2" "$ptop" <<'PY'
import os, stat, sys, tarfile
rel, arc, top = sys.argv[1:4]
def no(what):
    print("proxy_same: " + what)
    sys.exit(1)
want_files, want_dirs = {}, {"proxy"}
with tarfile.open(arc) as t:
    for m in t.getmembers():
        if not m.isreg():
            continue
        sub = m.name[len(top) + 1:]
        at = "x0ne-proxy" if sub == "x0ne-proxy" else "proxy/" + sub
        want_files[at] = t.extractfile(m).read()
        parts = at.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            want_dirs.add("/".join(parts[:i]))
for at, data in want_files.items():
    p = os.path.join(rel, at)
    try:
        s = os.lstat(p)
    except OSError:
        no("no " + at)
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_uid != os.getuid():
        no("%s is no regular file of one name and of this user (mode %o, %d names, uid %d)" % (at, s.st_mode, s.st_nlink, s.st_uid))
    if stat.S_IMODE(s.st_mode) != (0o755 if at == "x0ne-proxy" else 0o644):
        no("%s is of mode %o" % (at, stat.S_IMODE(s.st_mode)))
    if open(p, "rb").read() != data:
        no(at + " is not the archive's, byte for byte")
for d in want_dirs:
    try:
        s = os.lstat(os.path.join(rel, d))
    except OSError:
        no("no directory " + d)
    if not stat.S_ISDIR(s.st_mode) or stat.S_IMODE(s.st_mode) != 0o755 or s.st_uid != os.getuid():
        no("%s is no directory of mode 755 of this user (mode %o, uid %d)" % (d, s.st_mode, s.st_uid))
for cur, ds, fs in os.walk(os.path.join(rel, "proxy")):
    for n in ds + fs:
        at = os.path.relpath(os.path.join(cur, n), rel)
        if at not in want_files and at not in want_dirs:
            no(at + " is there, and the archive has no such file")
PY
}
# crafted <file> <kind> <marker>: the archive of a release that installs, written entry by
# entry (python3's tarfile), with one thing the installer must not take as it is. In place
# of x0ne-engine-cloud: symlink (a link to /etc/hostname), hardlink (to x0ne-engine),
# chardev, fifo. In place of x0ne-engine-proxy: dirproxy (a directory entry under that very
# name, no final slash, which tar -t lists as it lists the file). One more entry: extra
# (x0ne-engine-$target/extra), dotdot (../escape),
# absolute (/escape), dupcloud (x0ne-engine-cloud a second time, another program). One
# less: missingdocs (LICENSE and NOTICE), notopdir (no entry for the top directory).
# top000: the top directory of mode 0000, which the one who extracts it could not enter.
# dotslash: every name after ./. Installed, the mode or owner not kept: setuid (the
# binaries 4755), groupw (the binaries 0777), owner (every entry of uid 4242), proxy0644
# (x0ne-engine-proxy 0644, no x).
crafted() {
    archive "$tmp/crafted-base.tar.gz" "$3"
    python3 -I - "$tmp/pack" "x0ne-engine-$target" "$1" "$2" <<'PY'
import io, os, sys, tarfile
pack, top, out, kind = sys.argv[1:5]
src = os.path.join(pack, top)
pre = "./" if kind == "dotslash" else ""
uid = 4242 if kind == "owner" else 0
def info(name, typ=tarfile.REGTYPE, mode=0o755):
    i = tarfile.TarInfo(name)
    i.type, i.mode, i.uid, i.gid, i.mtime = typ, mode, uid, uid, 0
    return i
special = {"symlink": tarfile.SYMTYPE, "hardlink": tarfile.LNKTYPE, "chardev": tarfile.CHRTYPE, "fifo": tarfile.FIFOTYPE}
with tarfile.open(out, "w:gz", format=tarfile.GNU_FORMAT) as t:
    if kind != "notopdir":
        t.addfile(info(pre + top + "/", tarfile.DIRTYPE, 0 if kind == "top000" else 0o755))
    for n in sorted(os.listdir(src)):
        name = pre + top + "/" + n
        if kind == "missingdocs" and n in ("LICENSE", "NOTICE"):
            continue
        if n == "x0ne-engine-cloud" and kind in special:
            i = info(name, special[kind])
            i.linkname = {"symlink": "/etc/hostname", "hardlink": top + "/x0ne-engine"}.get(kind, "")
            t.addfile(i)
            continue
        if n == "x0ne-engine-proxy" and kind == "dirproxy":
            # tarfile adds a slash to a directory's name: the header of a regular file, its
            # type made a directory's (5), its checksum computed again.
            b = bytearray(info(name).tobuf(tarfile.GNU_FORMAT))
            b[156:157] = b"5"
            b[148:156] = b" " * 8
            b[148:156] = ("%06o\0 " % sum(b)).encode()
            t.fileobj.write(bytes(b))
            t.offset += len(b)
            continue
        data = open(os.path.join(src, n), "rb").read()
        mode = os.stat(os.path.join(src, n)).st_mode & 0o777
        if mode & 0o100:
            mode = {"setuid": 0o4755, "groupw": 0o777}.get(kind, mode)
        if kind == "proxy0644" and n == "x0ne-engine-proxy":
            mode = 0o644
        i = info(name, mode=mode)
        i.size = len(data)
        t.addfile(i, io.BytesIO(data))
        if kind == "dupcloud" and n == "x0ne-engine-cloud":
            data = b"#!/bin/sh\necho 'x0ne-engine-cloud TEST second entry'\n"
            i = info(name)
            i.size = len(data)
            t.addfile(i, io.BytesIO(data))
    extra = {"extra": top + "/extra", "dotdot": "../escape", "absolute": "/escape"}.get(kind)
    if extra:
        i = info(extra, mode=0o644)
        i.size = 12
        t.addfile(i, io.BytesIO(b"TEST escape\n"))
PY
    parchive "${1%/*}/$passet" "$3"
}
# deb <dir> <marker>: a stand-in x0ne-engine_amd64.deb (only the fake sudo receives it).
deb() {
    printf 'TEST deb %s\n' "$2" >"$1/x0ne-engine_amd64.deb"
}
# sha <file>: its SHA-256 (python3: Fedora's base image has no cmp, and the
# installer's own sha256sum is what is under test).
sha() {
    python3 -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"
}
# sums <dir> <file>...: SHA256SUMS of these files, in that directory, after the line
# "# x0ne-Engine <tag>" the release workflow writes first (<tag>: the directory's name). And
# of x0ne-proxy's archive when it is there, as the workflow lists every archive of a
# release; but with SUMS_PROXY=no, for a list that does not name it.
SUMS_PROXY=
sums() {
    dir=$1
    shift
    case " $* " in
        *" $passet "*) ;;
        *) if [ -f "$dir/$passet" ] && [ "$SUMS_PROXY" != no ]; then set -- "$@" "$passet"; fi ;;
    esac
    {
        printf '# x0ne-Engine %s\n' "${dir##*/}"
        (cd "$dir" && for f in "$@"; do printf '%s  %s\n' "$(sha "$f")" "$f"; done)
    } >"$dir/SHA256SUMS"
}
# receipt_of <directory of the eight files> <tag> [<x0ne-proxy's archive>]: the receipt an
# install of them leaves in its release's directory: the SHA-256 and the name of each, as a
# line of SHA256SUMS has them, of x0ne-proxy and of each file under proxy/ alike when that
# archive is given (preceipt_of), then the text of each of the three links. Without it: the
# receipt an install left before x0ne-proxy came with x0ne Engine.
receipt_of() {
    for f in $bins $docs; do printf '%s  %s\n' "$(sha "$1/$f")" "$f"; done
    [ -z "${3:-}" ] || preceipt_of "$3"
    for l in $links; do printf '../lib/x0ne/%s/%s\n' "$2" "$l"; done
}
# sign <dir> [<key> [<namespace>]]: <dir>/SHA256SUMS.sig, by default the TEST release key's
# signature in the release namespace, as the maintainer makes it.
sign() {
    ssh-keygen -Y sign -f "$tmp/keys/${2:-release}" -n "${3:-x0ne-engine-release}" "$1/SHA256SUMS" 2>"$tmp/sign.log" || {
        echo "FAIL  ssh-keygen -Y sign: $(cat "$tmp/sign.log")"
        exit 1
    }
}
# flip <file>: one byte changed.
flip() {
    python3 -I -c '
import sys
p = sys.argv[1]
b = bytearray(open(p, "rb").read())
b[len(b) // 2] ^= 1
open(p, "wb").write(b)' "$1"
}
# release <site> [<tag>]: the directory of that release, GitHub's layout.
release() {
    r="$tmp/www/$1/download/${2:-v$version}"
    mkdir -p "$r"
    echo "$r"
}

r=$(release good)
if [ -n "${ENGINE_ARCHIVE:-}" ]; then
    cp "$ENGINE_ARCHIVE" "$r/$asset"
    real=1
else
    archive "$r/$asset" "$version GOOD"
    real=0
fi
# The real x0ne-proxy: beside the real x0ne, or beside the fake one, which runs it.
preal=0
if [ -n "${PROXY_ARCHIVE:-}" ]; then
    cp "$PROXY_ARCHIVE" "$r/$passet"
    preal=1
fi
printf 'other\n' >"$r/x0ne-engine-other.txt"
deb "$r" GOOD
# install.sh is a release asset too, listed (the README's commands fetch it): the copy under test.
cp "$installer" "$r/install.sh"
sums "$r" "$asset" x0ne-engine-other.txt x0ne-engine_amd64.deb install.sh
sign "$r"
goodrel=$r
# evil_installer <dir>: an install.sh there that makes $tmp/canary-installer if it ever runs.
evil_installer() {
    printf '#!/bin/sh\ntouch "%s"\necho "TEST installer that must not run"\n' "$tmp/canary-installer" >"$1/install.sh"
}
older=$(release good v0.0.1-test)
archive "$older/$asset" "0.0.1-test OLDER"
deb "$older" OLDER
sums "$older" "$asset" x0ne-engine_amd64.deb
sign "$older"
# good2: the good release again, another archive of the same version (a reinstall).
r=$(release good2)
archive "$r/$asset" "$version GOOD2"
sums "$r" "$asset"
sign "$r"
good2rel=$r
# bad: the good SHA256SUMS and signature, the archive with one byte changed.
r=$(release bad)
cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
flip "$r/$asset"
r=$(release nosums)
archive "$r/$asset" NOSUMS
r=$(release unlisted)
archive "$r/$asset" UNLISTED
cp "$r/$asset" "$r/renamed.tar.gz"
sums "$r" renamed.tar.gz
rm "$r/renamed.tar.gz"
sign "$r"
r=$(release broken)
archive "$r/$asset" BROKEN "echo \"x0ne-engine: version 'GLIBC_2.99' not found\" >&2; exit 1"
sums "$r" "$asset"
sign "$r"
for v in flat noproxy nox0ne; do
    r=$(release "$v")
    archive "$r/$asset" "$version $v" "" "$v"
    sums "$r" "$asset"
    sign "$r"
done
for v in symlink hardlink chardev fifo dirproxy extra dotdot absolute dotslash setuid groupw owner dupcloud missingdocs notopdir proxy0644 top000; do
    r=$(release "crafted-$v")
    crafted "$r/$asset" "$v" "$version CRAFTED"
    sums "$r" "$asset"
    sign "$r"
done
# refusedengine: its x0ne-engine prints the line x0ne prints of a program it refuses, and
# exits 0, as x0ne --version does whatever it refuses.
r=$(release refusedengine)
archive "$r/$asset" "$version REFUSEDENGINE" 'echo "x0ne-engine: refused (TEST: it belongs to UID 4242)"'
sums "$r" "$asset"
sign "$r"
# Releases the signature must refuse. Their x0ne-engine creates $tmp/canary if it ever runs;
# canary, signed with the TEST key, shows that it does.
evil="touch '$tmp/canary'; echo pwned; echo 'x0ne-engine $version CANARY'"
r=$(release canary)
archive "$r/$asset" CANARY "$evil"
sums "$r" "$asset"
sign "$r"
# nosig: SHA256SUMS without its signature.
r=$(release nosig)
archive "$r/$asset" NOSIG "$evil"
deb "$r" NOSIG
sums "$r" "$asset" x0ne-engine_amd64.deb
# notasig: a .sig that is no signature.
r=$(release notasig)
archive "$r/$asset" NOTASIG "$evil"
sums "$r" "$asset"
printf -- '-----BEGIN SSH SIGNATURE-----\nU1NIU0lHAAAAAQ==\n-----END SSH SIGNATURE-----\n' >"$r/SHA256SUMS.sig"
# forged: who controls the release assets replaces the archive, the .deb and SHA256SUMS,
# and keeps the maintainer's signature.
r=$(release forged)
archive "$r/$asset" FORGED "$evil"
deb "$r" FORGED
evil_installer "$r"
sums "$r" "$asset" x0ne-engine_amd64.deb install.sh
cp "$goodrel/SHA256SUMS.sig" "$r/"
# otherkey: signed by another key.
r=$(release otherkey)
archive "$r/$asset" OTHERKEY "$evil"
deb "$r" OTHERKEY
evil_installer "$r"
sums "$r" "$asset" x0ne-engine_amd64.deb install.sh
sign "$r" other
# othernamespace: the release key, the namespace of a signed git commit.
r=$(release othernamespace)
archive "$r/$asset" OTHERNAMESPACE "$evil"
sums "$r" "$asset"
sign "$r" release git
# replay: the signed release v0.0.1-test, served as v$version.
r=$(release replay)
cp "$older/$asset" "$older/x0ne-engine_amd64.deb" "$older/SHA256SUMS" "$older/SHA256SUMS.sig" "$r/"
evil_installer "$r"
# emptyinst: an install.sh of no byte, which the server answers with 200.
r=$(release emptyinst)
: >"$r/install.sh"
# evil_whole <file> <bytes>: a script of <bytes> bytes there (a multiple of 8) that makes
# $tmp/canary-installer if it ever runs. After its first lines, padded to a multiple of 8
# bytes, each line is ": whole": the line an earlier one-line command of the README wrote
# after a download that had ended well, and took as the proof of it. Cut at any multiple of
# 8 bytes past its first lines, it still ends with that line, whole.
evil_whole() {
    python3 -I -c '
import sys
out, n, canary = sys.argv[1], int(sys.argv[2]), sys.argv[3]
head = ("#!/bin/sh\ntouch \"%s\"\necho \"TEST installer that must not run\"\n" % canary).encode()
head += b"#" * (7 - len(head) % 8) + b"\n"
assert len(head) % 8 == 0 and n % 8 == 0 and n > len(head)
open(out, "wb").write(head + b": whole\n" * ((n - len(head)) // 8))' "$1" "$2" "$tmp/canary-installer"
}
# cutwhole: such an install.sh, which the server cuts short as it does those of cut (the
# size announced, half of it sent): the half that comes ends with the line ": whole".
r=$(release cutwhole)
evil_whole "$r/install.sh" 4096
# endless-whole: such an install.sh of 65536 bytes, which the server answers with no size
# announced and goes on with that line, without end: cut at 1 MiB, it ends with it.
r=$(release endless-whole)
evil_whole "$r/install.sh" 65536
# insttampered: the good list and signature, install.sh replaced.
r=$(release insttampered)
cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
evil_installer "$r"
# noline: signed, but without the line that names the release.
r=$(release noline)
archive "$r/$asset" NOLINE "$evil"
sums "$r" "$asset"
awk 'NR > 1' "$r/SHA256SUMS" >"$r/SHA256SUMS.new"
mv "$r/SHA256SUMS.new" "$r/SHA256SUMS"
sign "$r"
# For the .deb steps of docs/install.md: the .deb changed, not listed, missing.
r=$(release debtampered)
cp "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
deb "$r" TAMPERED
r=$(release debunlisted)
deb "$r" UNLISTED
printf 'other\n' >"$r/x0ne-engine-other.txt"
sums "$r" x0ne-engine-other.txt
sign "$r"
r=$(release debmissing)
cp "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
# The caps of install.sh, checked before anything reads a download: SHA256SUMS and its
# signature 65536 bytes each, the archive 134217728 (128 MiB).
cap_list=65536
cap_archive=134217728
# pad <file> <size>: one comment line appended, so that <file> is <size> bytes exactly.
pad() {
    python3 -I -c '
import sys
p, n = sys.argv[1], int(sys.argv[2])
b = open(p, "rb").read()
need = n - len(b)
assert need >= 3, need
open(p, "wb").write(b + b"#" + b"x" * (need - 2) + b"\n")' "$1" "$2"
}
# bigsums: a signed SHA256SUMS of the cap plus one byte; atcap: of the cap exactly, which installs.
r=$(release bigsums)
cp "$goodrel/$asset" "$goodrel/$passet" "$r/"
sums "$r" "$asset"
pad "$r/SHA256SUMS" $((cap_list + 1))
sign "$r"
r=$(release atcap)
cp "$goodrel/$asset" "$goodrel/$passet" "$r/"
sums "$r" "$asset"
pad "$r/SHA256SUMS" "$cap_list"
sign "$r"
# bigsig: the good list, and a signature of the cap plus one byte.
r=$(release bigsig)
cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/SHA256SUMS" "$r/"
python3 -I -c 'import sys; open(sys.argv[1], "wb").write(b"S" * int(sys.argv[2]))' "$r/SHA256SUMS.sig" $((cap_list + 1))
# bigarchive: a signed list, and an archive of the cap plus one byte (sparse: no disk used).
r=$(release bigarchive)
python3 -I -c 'import sys; f = open(sys.argv[1], "wb"); f.truncate(int(sys.argv[2]))' "$r/$asset" $((cap_archive + 1))
{
    printf '# x0ne-Engine v%s\n' "$version"
    printf '%064d  %s\n' 0 "$asset"
    printf '%064d  %s\n' 0 "$passet"
} >"$r/SHA256SUMS"
sign "$r"
# x0ne-proxy's archive, the second of a release. pmissing: listed, and not served. punlisted:
# served, and not listed. pbad: listed, one byte changed. pbig: the cap plus one byte
# (sparse), under a list that names it.
r=$(release pmissing)
archive "$r/$asset" "$version PMISSING"
sums "$r" "$asset"
sign "$r"
rm "$r/$passet"
r=$(release punlisted)
archive "$r/$asset" "$version PUNLISTED"
SUMS_PROXY=no
sums "$r" "$asset"
SUMS_PROXY=
sign "$r"
r=$(release pbad)
archive "$r/$asset" "$version PBAD"
sums "$r" "$asset"
sign "$r"
flip "$r/$passet"
r=$(release pbig)
archive "$r/$asset" "$version PBIG"
python3 -I -c 'import sys; f = open(sys.argv[1], "wb"); f.truncate(int(sys.argv[2]))' "$r/$passet" $((cap_archive + 1))
{
    printf '# x0ne-Engine v%s\n' "$version"
    printf '%s  %s\n' "$(sha "$r/$asset")" "$asset"
    printf '%064d  %s\n' 0 "$passet"
} >"$r/SHA256SUMS"
sign "$r"
# pcrafted-<kind>: a release that installs, but for x0ne-proxy's archive (parchive).
pkinds_refused="symlink hardlink fifo dirbin dotdot absolute dotslash extra nobin notool notoml deep hidden dup emptydir fileanddir notop many"
for k in $pkinds_refused modes dirs000; do
    r=$(release "pcrafted-$k")
    archive "$r/$asset" "$version PCRAFTED"
    parchive "$r/$passet" "$version PCRAFTED" "$k"
    sums "$r" "$asset"
    sign "$r"
done
# pnoline, psuffix, pother: its x0ne-proxy prints no version line, one with more after the
# version (as a build for a node of development does), the line of another version.
for c in "pnoline:x0ne-proxy: TEST it prints no version" "psuffix:x0ne-proxy $version (dev-node)" "pother:x0ne-proxy 9.9.9"; do
    r=$(release "${c%%:*}")
    archive "$r/$asset" "$version PSAYS"
    parchive "$r/$passet" "$version PSAYS" "" "${c#*:}"
    sums "$r" "$asset"
    sign "$r"
done
# cut, cutasset, cutclean: the good release, served cut short (the server announces the
# size, sends half, closes): every file of cut and cutclean, the archive alone of cutasset;
# cutclean ends TLS cleanly (close_notify) before it closes.
for site in cut cutasset cutclean; do
    r=$(release "$site")
    cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
done
# (cut serves install.sh too, cut short like the rest: docs/install.md's one-line command.)
cp "$goodrel/install.sh" "$tmp/www/cut/download/v$version/"
# over-sums, over-sig, over-inst: the good release, install.sh with it, one file of which
# (SHA256SUMS, its signature, install.sh) the server answers, the first time it is asked for
# since the log of requests was emptied, with 1000 bytes more announced than the file holds:
# it sends the file whole, ends TLS cleanly and closes, so that curl has every byte and ends
# in error all the same (18). Asked for again, the file comes as it is.
for site in over-sums over-sig over-inst; do
    r=$(release "$site")
    cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/x0ne-engine_amd64.deb" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$goodrel/install.sh" "$r/"
done
# over-deb, over-asset: the same for the last download of the .deb steps of docs/install.md
# and of "Verify a release by hand": the .deb, the archive, answered that way the first time.
for site in over-deb over-asset; do
    r=$(release "$site")
    cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/x0ne-engine_amd64.deb" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
done
# atsize-sig: the good release, install.sh and the .deb with it, whose SHA256SUMS.sig is the
# good signature followed by other bytes, 65536 bytes in all: the size the blocks of the
# README and of docs/install.md give it, so what such a block keeps of a longer answer cut
# there. ssh-keygen -Y verify reads the signature and not what follows it (checked below): the
# signature would not refuse that file, its size does.
r=$(release atsize-sig)
cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/x0ne-engine_amd64.deb" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$goodrel/install.sh" "$r/"
pad=$((65536 - $(wc -c <"$r/SHA256SUMS.sig")))
head -c "$pad" /dev/zero | tr '\0' 'x' >>"$r/SHA256SUMS.sig"
printf '%s\n' "$allowed" | sed "s|$real_key|$test_key|" >"$tmp/atsize.allowed"
if [ "$(wc -c <"$r/SHA256SUMS.sig" | tr -d ' ')" = 65536 ] &&
    ssh-keygen -Y verify -f "$tmp/atsize.allowed" -I dev@x0ne.co -n x0ne-engine-release -s "$r/SHA256SUMS.sig" <"$r/SHA256SUMS" >/dev/null 2>&1; then
    ok "atsize-sig: a signature file of 65536 bytes, the good signature then other bytes, verifies with ssh-keygen -Y verify: the signature does not refuse it"
else
    ko "atsize-sig: the signature file is not 65536 bytes, or ssh-keygen -Y verify refuses the good signature followed by other bytes (then the case below tests nothing)"
fi
# endless-sums, endless-sig, endless-archive: the good release, one file of which the server
# answers with no size announced and no end (SHA256SUMS, its signature, the archive).
for site in endless-sums endless-sig endless-archive; do
    r=$(release "$site")
    cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
done
# What the server sends of such an answer when no one stops it: 8 MiB past the cap of the
# file, so that an installer that reads it all fails its case without filling the disk.
endless_extra=8388608
# The good release again, one file of which the server answers and then holds the connection
# open, sending nothing more, until the client closes it or stall_hold seconds have passed
# (a port of its own does so from the connection on, before TLS: mute_url):
# silent-sums, silent-sig: no answer at all (SHA256SUMS, its signature); half-archive: the
# size of the archive announced, half of it sent; pastcap-sums: SHA256SUMS with no size
# announced, its cap and one byte sent; slow-sums, slow-sig, slow-archive: no size
# announced, 2048 bytes every half second, faster than a stall and without end.
for site in silent-sums silent-sig half-archive pastcap-sums slow-sums slow-sig slow-archive; do
    r=$(release "$site")
    cp "$goodrel/$asset" "$goodrel/$passet" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
done
stall_hold=33

# ── Servers: HTTPS (files, and /redirect/ to HTTP), plain HTTP ───────────────
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=127.0.0.1 \
    -addext subjectAltName=IP:127.0.0.1 \
    -keyout "$tmp/key.pem" -out "$tmp/cert.pem" >/dev/null 2>&1
python3 -I -c '
import functools, http.server, os, socket, ssl, sys, threading, time
www, cert, key, portfile, log = sys.argv[1:6]
cap_list, cap_archive, endless_extra, stall_hold = (int(a) for a in sys.argv[6:10])
# The file of each endless site that is answered with no size and no end, and its cap.
endless = {"/endless-sums/": ("/SHA256SUMS", cap_list), "/endless-sig/": ("/SHA256SUMS.sig", cap_list),
           "/endless-archive/": (".tar.gz", cap_archive), "/endless-inst/": ("/install.sh", 1048576),
           "/endless-whole/": ("/install.sh", 1048576)}
# The file of each site that is answered whole under a size announced 1000 bytes larger, once.
over = {"/over-sums/": "/SHA256SUMS", "/over-sig/": "/SHA256SUMS.sig", "/over-inst/": "/install.sh",
        "/over-deb/": "/x0ne-engine_amd64.deb", "/over-asset/": ".tar.gz"}
# The file of each site that is answered and then held, and how.
held = {"/silent-sums/": ("/SHA256SUMS", "silent"), "/silent-sig/": ("/SHA256SUMS.sig", "silent"),
        "/half-archive/": (".tar.gz", "half"), "/pastcap-sums/": ("/SHA256SUMS", "pastcap"),
        "/slow-sums/": ("/SHA256SUMS", "slow"), "/slow-sig/": ("/SHA256SUMS.sig", "slow"),
        "/slow-archive/": (".tar.gz", "slow")}
class Files(http.server.SimpleHTTPRequestHandler):
    scheme = "https"
    def hold(self):
        # Nothing more is sent: until the client closes, or stall_hold seconds.
        end = time.monotonic() + stall_hold
        try:
            while time.monotonic() < end:
                self.connection.settimeout(max(0.1, end - time.monotonic()))
                if not self.connection.recv(1024):
                    break
        except OSError:
            pass
        self.close_connection = True
    def __init__(self, *a, **k):
        super().__init__(*a, directory=www, **k)
    def log_message(self, *a):
        pass
    def do_GET(self):
        with open(log, "a") as f:
            f.write(self.scheme + " " + self.path + "\n")
        if self.path.startswith("/redirect/"):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:%d/%s" % (plain.server_address[1], self.path[len("/redirect/"):]))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        for site, (end, cap) in endless.items():
            if self.path.startswith(site) and self.path.endswith(end):
                # No Content-Length: the body ends when the connection closes. Sent until the
                # client closes, or cap + endless_extra bytes.
                self.send_response(200)
                self.end_headers()
                block = b"#" * 65536
                sent = 0
                try:
                    if site == "/endless-whole/":
                        # The file of the site first, a script; then its last line, without end.
                        first = open(os.path.join(www, self.path.lstrip("/")), "rb").read()
                        self.wfile.write(first)
                        sent = len(first)
                        block = b": whole\n" * 8192
                    while sent < cap + endless_extra:
                        self.wfile.write(block)
                        sent += len(block)
                except OSError:
                    pass
                self.close_connection = True
                return
        for site, end in over.items():
            if self.path.startswith(site) and self.path.endswith(end):
                # The first request for it in the log (this one, written above): 1000 bytes more
                # announced than the file holds, the file whole, TLS ended cleanly, closed.
                with open(log) as f:
                    seen = sum(1 for line in f if line.rstrip("\n") == self.scheme + " " + self.path)
                if seen == 1:
                    data = open(os.path.join(www, self.path.lstrip("/")), "rb").read()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data) + 1000))
                    self.end_headers()
                    self.wfile.write(data)
                    self.wfile.flush()
                    self.connection.unwrap()
                    self.close_connection = True
                    return
        for site, (end, how) in held.items():
            if self.path.startswith(site) and self.path.endswith(end):
                if how == "silent":
                    return self.hold()
                self.send_response(200)
                if how == "half":
                    data = open(os.path.join(www, self.path.lstrip("/")), "rb").read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data[: len(data) // 2])
                    self.wfile.flush()
                    return self.hold()
                self.end_headers()
                if how == "pastcap":
                    self.wfile.write(b"#" * (cap_list + 1))
                    self.wfile.flush()
                    return self.hold()
                end = time.monotonic() + stall_hold
                try:
                    while time.monotonic() < end:
                        self.wfile.write(b"#" * 2048)
                        self.wfile.flush()
                        time.sleep(0.5)
                except OSError:
                    pass
                self.close_connection = True
                return
        clean = self.path.startswith("/cutclean/")
        if clean or self.path.startswith(("/cut/", "/cutwhole/")) or (self.path.startswith("/cutasset/") and self.path.endswith(".tar.gz")):
            data = open(os.path.join(www, self.path.lstrip("/")), "rb").read()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data) + 1000))
            self.end_headers()
            self.wfile.write(data[: len(data) // 2])
            self.wfile.flush()
            if clean:
                self.connection.unwrap()
            self.close_connection = True
            return
        super().do_GET()
class Plain(Files):
    scheme = "http"
tls = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
c.load_cert_chain(cert, key)
tls.socket = c.wrap_socket(tls.socket, server_side=True)
plain = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Plain)
threading.Thread(target=plain.serve_forever, daemon=True).start()
# A port that takes a connection and never says a word, TLS included: held until the client
# closes it, or stall_hold seconds.
mute = socket.socket()
mute.bind(("127.0.0.1", 0))
mute.listen(8)
def keep(conn):
    end = time.monotonic() + stall_hold
    try:
        while time.monotonic() < end:
            conn.settimeout(max(0.1, end - time.monotonic()))
            if not conn.recv(4096):
                break
    except OSError:
        pass
    conn.close()
def keep_all():
    while True:
        threading.Thread(target=keep, args=(mute.accept()[0],), daemon=True).start()
threading.Thread(target=keep_all, daemon=True).start()
open(portfile + ".tmp", "w").write("%d %d %d\n" % (tls.server_address[1], plain.server_address[1], mute.getsockname()[1]))
os.replace(portfile + ".tmp", portfile)
tls.serve_forever()' "$tmp/www" "$tmp/cert.pem" "$tmp/key.pem" "$tmp/ports" "$tmp/requests" \
    "$cap_list" "$cap_archive" "$endless_extra" "$stall_hold" >"$tmp/server.log" 2>&1 &
echo "$!" >>"$tmp/pids"
i=0
while [ ! -s "$tmp/ports" ] && [ "$i" -lt 100 ]; do
    sleep 0.1
    i=$((i + 1))
done
[ -s "$tmp/ports" ] || {
    echo "FAIL  the test server did not start: $(cat "$tmp/server.log")"
    exit 1
}
read -r https_port http_port mute_port <"$tmp/ports"
url="https://127.0.0.1:${https_port}"
http_url="http://127.0.0.1:${http_port}"
mute_url="https://127.0.0.1:${mute_port}"
# Controls: each server answers, so a refusal comes from the installer.
curl -fsS --cacert "$tmp/cert.pem" "$url/good/download/v$version/SHA256SUMS" >/dev/null
curl -fsS "$http_url/good/download/v$version/SHA256SUMS" >/dev/null
curl -fsSL --cacert "$tmp/cert.pem" "$url/redirect/good/download/v$version/SHA256SUMS" >/dev/null

# ── PATHs: without gh, ssh-keygen or curl; fakes of the programs the cases replace ─
# strip <dir> <name>...: <dir> links every program of PATH but these.
strip() {
    out=$1
    shift
    mkdir "$out"
    IFS=:
    for d in $PATH; do
        for f in "$d"/*; do
            [ -e "$f" ] || continue
            p=${f##*/}
            skip=0
            for s in "$@"; do [ "$p" = "$s" ] && skip=1; done
            [ "$skip" = 1 ] || [ -e "$out/$p" ] || ln -s "$f" "$out/$p"
        done
    done
    unset IFS
}
strip "$tmp/nogh" gh
strip "$tmp/nocurl" gh curl
strip "$tmp/nossh" gh ssh-keygen
# A fake curl: the real one without --max-filesize and its value, as curl before 8.4.0 is
# on an answer whose size is not announced (the option then has no effect, curl(1)).
mkdir "$tmp/oldcurl"
cat >"$tmp/oldcurl/curl" <<EOF
#!/bin/sh
# TEST fake curl, see above.
skip=0
for a; do
    shift
    if [ "\$skip" = 1 ]; then skip=0; continue; fi
    if [ "\$a" = --max-filesize ]; then skip=1; continue; fi
    set -- "\$@" "\$a"
done
exec "$(command -v curl)" "\$@"
EOF
chmod 0755 "$tmp/oldcurl/curl"
# A fake curl that requests nothing: it writes the file FAKE_CURL_BODY names to its output,
# whatever becomes of it there (a reader that has left too), and exits FAKE_CURL_EXIT (0):
# what a curl that fails leaves once the bytes went out, and what one leaves whose last
# bytes were still in the pipe when the reader stopped.
mkdir "$tmp/saycurl"
# shellcheck disable=SC2016 # the text of the fake
printf '#!/bin/sh\n# TEST fake curl, see above.\ncat "$FAKE_CURL_BODY" 2>/dev/null\nexit "${FAKE_CURL_EXIT:-0}"\n' >"$tmp/saycurl/curl"
# Two fakes of head, for head -c alone (else the real one): failhead copies as the real one
# does, then exits 1 (for the size FAKE_HEAD_C alone, when it is set); fullhead writes to
# /dev/full, as on a disk with no room left.
mkdir "$tmp/failhead" "$tmp/fullhead"
# shellcheck disable=SC2016 # the text of the fakes
{
    printf '#!/bin/sh\n# TEST fake head, see above.\n"%s" "$@" || exit\n[ "${1:-}" != -c ] || [ "${FAKE_HEAD_C:-${2:-}}" != "${2:-}" ] || exit 1\n' "$(command -v head)" >"$tmp/failhead/head"
    printf '#!/bin/sh\n# TEST fake head, see above.\n[ "${1:-}" = -c ] || exec "%s" "$@"\nexec "%s" "$@" >/dev/full\n' "$(command -v head)" "$(command -v head)" >"$tmp/fullhead/head"
}
chmod 0755 "$tmp/saycurl/curl" "$tmp/failhead/head" "$tmp/fullhead/head"
# Does this system's curl stop a transfer of no announced size at --max-filesize (8.4.0 and
# later, curl(1))? Read from its version: the endless cases expect its exit 63 only then.
curl_stops=0
cv=$(curl --version | awk 'NR == 1 { print $2 }')
cmaj=${cv%%.*}
cmin=${cv#*.}
cmin=${cmin%%.*}
case "$cmaj:$cmin" in
    *[!0-9:]* | :* | *:) echo "FAIL  the version of curl cannot be read: $cv" && exit 1 ;;
esac
if [ "$cmaj" -gt 8 ] || { [ "$cmaj" -eq 8 ] && [ "$cmin" -ge 4 ]; }; then curl_stops=1; fi
# A fake wc: the real one, each answer noted, so that a case reads the size a download had
# when the installer read it; FAKE_WC_SAY is answered instead when it is set.
mkdir "$tmp/wclog"
cat >"$tmp/wclog/wc" <<EOF
#!/bin/sh
# TEST fake wc, see above.
out=\$("$(command -v wc)" "\$@") || exit
[ -z "\${FAKE_WC_SAY:-}" ] || out=\$FAKE_WC_SAY
[ -z "\${FAKE_WC_LOG:-}" ] || printf '%s\n' "\$out" | tr -d ' ' >>"\$FAKE_WC_LOG"
printf '%s\n' "\$out"
EOF
# A fake head: the real one. FAKE_HEAD=noc: it has no -c, as a head that is neither GNU's
# nor busybox's may not; FAKE_HEAD=fails: it copies, then fails.
mkdir "$tmp/headfake"
cat >"$tmp/headfake/head" <<EOF
#!/bin/sh
# TEST fake head, see above.
if [ "\${1:-}" = -c ]; then
    case "\${FAKE_HEAD:-}:\${2:-}" in
        noc:*)
            echo "head: invalid option -- 'c'" >&2
            exit 1
            ;;
        fails:*)
            "$(command -v head)" "\$@"
            exit 1
            ;;
    esac
fi
exec "$(command -v head)" "\$@"
EOF
# A sh under which no file can pass FAKE_FSIZE_BLOCKS blocks of 512 bytes: the system
# refuses the write that would (EFBIG; the signal that comes with it is ignored, so that
# nothing is killed and no core is made). An installer that lets a download grow fails there.
mkdir "$tmp/fsize"
cat >"$tmp/fsize/sh" <<'EOF'
#!/bin/sh
# TEST sh with a file size limit, see above.
trap '' XFSZ
ulimit -f "$FAKE_FSIZE_BLOCKS"
exec sh "$@"
EOF
chmod 0755 "$tmp/wclog/wc" "$tmp/headfake/head" "$tmp/fsize/sh"

# The fake ssh-keygen of OpenSSH 8.0, which has no -Y: its usage, exit 1, whatever it is asked.
mkdir "$tmp/oldssh"
cat >"$tmp/oldssh/ssh-keygen" <<'SSH'
#!/bin/sh
# TEST fake ssh-keygen (OpenSSH 8.0 usage text).
echo "ssh-keygen: invalid option -- 'Y'" >&2
echo "usage: ssh-keygen [-q] [-b bits] [-t dsa | ecdsa | ed25519 | rsa] [-m format]" >&2
echo "       ssh-keygen -Q -f krl_file file ..." >&2
exit 1
SSH
chmod 0755 "$tmp/oldssh/ssh-keygen"
mkdir "$tmp/uname"
real_uname=$(command -v uname)
cat >"$tmp/uname/uname" <<EOF
#!/bin/sh
# TEST fake uname: the OS and CPU of FAKE_UNAME_S and FAKE_UNAME_M; then it exits with
# FAKE_UNAME_RC (0 by default), as a uname that printed and failed.
case "\$1" in
    -s) echo "\$FAKE_UNAME_S" ;;
    -m) echo "\$FAKE_UNAME_M" ;;
    *) exec "$real_uname" "\$@" ;;
esac
exit "\${FAKE_UNAME_RC:-0}"
EOF
chmod 0755 "$tmp/uname/uname"
# The fake sudo of the docs/install.md replays: records its arguments and the SHA-256 of the last
# one, runs nothing.
mkdir "$tmp/sudo"
cat >"$tmp/sudo/sudo" <<'SUDO'
#!/bin/sh
# TEST fake sudo: runs nothing.
for last; do :; done
printf '%s sha256=%s\n' "$*" "$(python3 -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$last")" >>"$FAKE_SUDO_LOG"
SUDO
chmod 0755 "$tmp/sudo/sudo"
# A fake mv: the real one; but the rename of one verified file onto its name in its release's
# directory (FAKE_MV_AT, by default x0ne-engine-cloud, the third of the eight) fails
# (FAKE_MV=fail), or the installer gets SIGTERM there (FAKE_MV=term; int, hup, quit, pipe:
# that signal); or the rename of a command's link onto its name fails (FAKE_MV=linkfail); or
# x0ne, once renamed onto its name there, has no x permission left (FAKE_MV=spoil), as a
# program is where none can run; or the rename of the link of the second command,
# x0ne-engine, waits until the file FAKE_MV_GO is there, a minute at most (FAKE_MV=hold).
# Just before it sends a signal, it writes the signal's name and the name renamed onto to
# the file FAKE_MV_MARK, when that is set.
mkdir "$tmp/fakemv"
cat >"$tmp/fakemv/mv" <<EOF
#!/bin/sh
# TEST fake mv, see above.
sent() { [ -z "\${FAKE_MV_MARK:-}" ] || echo "\$1 \$2" >"\$FAKE_MV_MARK"; }
for last; do :; done
for a; do
    case \${FAKE_MV:-}:\$a in
        fail:*/.local/lib/x0ne/v*/\${FAKE_MV_AT:-x0ne-engine-cloud} | linkfail:*/.x0ne-link.*) echo "mv: TEST failure" >&2 && exit 1 ;;
        term:*/.local/lib/x0ne/v*/\${FAKE_MV_AT:-x0ne-engine-cloud}) sent TERM "\$a"; kill -TERM "\$PPID" && exit 1 ;;
        int:*/.local/lib/x0ne/v*/x0ne-engine-cloud) sent INT "\$a"; kill -INT "\$PPID" && exit 1 ;;
        hup:*/.local/lib/x0ne/v*/x0ne-engine-cloud) sent HUP "\$a"; kill -HUP "\$PPID" && exit 1 ;;
        quit:*/.local/lib/x0ne/v*/x0ne-engine-cloud) sent QUIT "\$a"; kill -QUIT "\$PPID" && exit 1 ;;
        pipe:*/.local/lib/x0ne/v*/x0ne-engine-cloud) sent PIPE "\$a"; kill -PIPE "\$PPID" && exit 1 ;;
        spoil:*/.local/lib/x0ne/v*/x0ne)
            "$(command -v mv)" "\$@" || exit
            exec "$(command -v chmod)" a-x "\$last"
            ;;
    esac
done
case \${FAKE_MV:-}:\$last in hold:*/.local/bin/x0ne-engine)
    i=0
    while [ ! -e "\$FAKE_MV_GO" ] && [ "\$i" -lt 600 ]; do
        "$(command -v sleep)" 0.1
        i=\$((i + 1))
    done
    ;;
esac
exec "$(command -v mv)" "\$@"
EOF
# A fake tar: the real one; but its detailed listing (-tvzf) stops after one line, with
# exit 2 (FAKE_TAR=cut), as a read that fails half way, or with exit 0 (FAKE_TAR=short).
mkdir "$tmp/tarcut"
cat >"$tmp/tarcut/tar" <<EOF
#!/bin/sh
# TEST fake tar, see above.
case "\${FAKE_TAR:-}:\$1" in
    cut:-tvzf | short:-tvzf)
        "$(command -v tar)" "\$@" | "$(command -v head)" -n 1
        [ "\$FAKE_TAR" = short ] || exit 2
        exit 0
        ;;
esac
exec "$(command -v tar)" "\$@"
EOF
# A fake readlink: the real one; first it makes FAKE_PLANT, a directory with a file and
# another named as a program of a release, as an account could between the checks of the
# directories and their use. Asked for a link that
# FAKE_READLINK_FAIL matches (a pattern), it prints what the real one prints, then fails, as
# on a read error.
mkdir "$tmp/plantlink"
cat >"$tmp/plantlink/readlink" <<EOF
#!/bin/sh
# TEST fake readlink, see above.
if [ -n "\${FAKE_PLANT:-}" ] && [ ! -e "\$FAKE_PLANT" ]; then
    "$(command -v mkdir)" -p "\$FAKE_PLANT" && echo planted >"\$FAKE_PLANT/file" && echo planted >"\$FAKE_PLANT/x0ne"
fi
for last; do :; done
case \$last in \${FAKE_READLINK_FAIL:-/nonexistent})
    "$(command -v readlink)" "\$@"
    echo "readlink: TEST: Input/output error" >&2
    exit 1
    ;;
esac
exec "$(command -v readlink)" "\$@"
EOF
# A fake chmod: the real one; but what FAKE_CHMOD_KEEP matches (a pattern) is given 0644,
# whatever is asked, and what FAKE_CHMOD_DEAF matches is left as it is, exit 0: as a mount
# that keeps no mode shows them.
mkdir "$tmp/keepchmod"
cat >"$tmp/keepchmod/chmod" <<EOF
#!/bin/sh
# TEST fake chmod, see above.
for last; do :; done
case \$last in
    \${FAKE_CHMOD_KEEP:-/nonexistent}) exec "$(command -v chmod)" 0644 "\$last" ;;
    \${FAKE_CHMOD_DEAF:-/nonexistent}) exit 0 ;;
esac
exec "$(command -v chmod)" "\$@"
EOF
# A fake ls: the real one; for ls -ldn of what FAKE_LS_FOREIGN matches (a pattern), uid 4242,
# as a mount made with uid= shows what is on it.
real_ls=$(command -v ls)
real_awk=$(command -v awk)
mkdir "$tmp/uidls"
cat >"$tmp/uidls/ls" <<EOF
#!/bin/sh
# TEST fake ls, see above.
for last; do :; done
case "\$1:\$last" in -ldn:\${FAKE_LS_FOREIGN:-/nonexistent}) "$real_ls" "\$@" | "$real_awk" '{ \$3 = 4242; print }'; exit ;; esac
exec "$real_ls" "\$@"
EOF
# A fake mkdir: the real one; then what FAKE_MKDIR_OPEN matches (a pattern), once made, is
# given mode FAKE_MKDIR_MODE (0777 by default), as a mount that keeps no mode shows it; and
# with FAKE_MKDIR_PLANT set, a directory "replaced" is made in it, with a program x0ne, as
# another account could in a directory it can write.
mkdir "$tmp/openmkdir"
cat >"$tmp/openmkdir/mkdir" <<EOF
#!/bin/sh
# TEST fake mkdir, see above.
"$(command -v mkdir)" "\$@" || exit
for last; do :; done
case \$last in \${FAKE_MKDIR_OPEN:-/nonexistent})
    "$(command -v chmod)" "\${FAKE_MKDIR_MODE:-0777}" "\$last"
    if [ -n "\${FAKE_MKDIR_PLANT:-}" ]; then
        "$(command -v mkdir)" -m 0755 "\$last/replaced"
        echo "TEST planted, never verified" >"\$last/replaced/x0ne"
    fi
    ;;
esac
EOF
# A fake ln: the real one; but a hard link (no -s) of a verified file into its release's
# directory (FAKE_LN_AT; the receipt and any of the eight when it is not set) fails, with the
# words link(2)'s error has: FAKE_LN=xdev, across
# a mount point (EXDEV); noperm, on a filesystem without hard links (EPERM); fail, another.
# FAKE_LN=work: the hard link that gives x0ne-proxy its second name, beside the x0ne
# extracted in the work directory, fails (EPERM).
# FAKE_LN=astray: a command's link (-s) is made with another text, ../lib/x0ne/astray, as
# where it would lead nowhere; FAKE_LN=older: with ../lib/x0ne/v0.0.1-test/x0ne, a program
# that runs and is not the one installed. Once it made a link whose name FAKE_LN_TERM matches, it sends
# the signal FAKE_SIGNAL (TERM by default) to the installer, whose process ID the file
# FAKE_PID_FILE holds.
mkdir "$tmp/fakeln"
cat >"$tmp/fakeln/ln" <<EOF
#!/bin/sh
# TEST fake ln, see above.
hard=1
for a; do case \$a in -s*) hard=0 ;; esac; done
for last; do :; done
if [ "\$hard" = 0 ] && [ "\${FAKE_LN:-}" = astray ]; then exec "$(command -v ln)" -sT -- ../lib/x0ne/astray "\$last"; fi
if [ "\$hard" = 0 ] && [ "\${FAKE_LN:-}" = older ]; then exec "$(command -v ln)" -sT -- ../lib/x0ne/v0.0.1-test/x0ne "\$last"; fi
if [ "\$hard" = 1 ] && [ "\${FAKE_LN:-}" = work ]; then
    case \$last in */.install.*/x0ne-engine-$target/$pbin)
        echo "ln: TEST: failed to create hard link: Operation not permitted" >&2
        exit 1
        ;;
    esac
fi
if [ "\$hard" = 1 ] && [ -n "\${FAKE_LN:-}" ] && [ "\$FAKE_LN" != astray ] && [ "\$FAKE_LN" != older ] && [ "\$FAKE_LN" != work ]; then
    for a; do
        case \$last:\$a in */.x0ne-new.*:*/x0ne-engine-$target/\${FAKE_LN_AT:-*})
            case \$FAKE_LN in
                xdev) echo "ln: TEST: failed to create hard link: Invalid cross-device link" >&2 ;;
                noperm) echo "ln: TEST: failed to create hard link: Operation not permitted" >&2 ;;
                *) echo "ln: TEST failure" >&2 ;;
            esac
            exit 1
            ;;
        esac
    done
fi
"$(command -v ln)" "\$@" || exit
for last; do :; done
case \$last in \${FAKE_LN_TERM:-/nonexistent}) read -r pid <"\$FAKE_PID_FILE" && kill -"\${FAKE_SIGNAL:-TERM}" "\$pid" ;; esac
exit 0
EOF
# A fake mkdir and a fake ls for the lock: the real ones. Before it makes what
# FAKE_MKDIR_HOLD matches (a pattern), mkdir waits until the file FAKE_HOLD_GO is there, a
# minute at most, and says that it waits by making FAKE_HOLD_GO.at; ls does the same before
# ls -ldn of what FAKE_LS_HOLD matches. Once it made what FAKE_MKDIR_TERM matches, mkdir
# sends the signal FAKE_SIGNAL (TERM by default) to the installer, whose process ID the
# file FAKE_PID_FILE holds (mkdir's parent is, under bash, a subshell of the installer).
mkdir "$tmp/fakelock"
cat >"$tmp/fakelock/mkdir" <<EOF
#!/bin/sh
# TEST fake mkdir, see above.
for last; do :; done
case \$last in \${FAKE_MKDIR_HOLD:-/nonexistent})
    : >"\$FAKE_HOLD_GO.at"
    i=0
    while [ ! -e "\$FAKE_HOLD_GO" ] && [ "\$i" -lt 600 ]; do
        "$(command -v sleep)" 0.1
        i=\$((i + 1))
    done
    ;;
esac
"$(command -v mkdir)" "\$@" || exit
case \$last in \${FAKE_MKDIR_TERM:-/nonexistent}) read -r pid <"\$FAKE_PID_FILE" && kill -"\${FAKE_SIGNAL:-TERM}" "\$pid" ;; esac
exit 0
EOF
# A sh that notes its process ID in FAKE_PID_FILE, then becomes sh: the installer's own ID.
mkdir "$tmp/pidsh"
# shellcheck disable=SC2016 # the text of that sh
printf '#!/bin/sh\n# TEST sh, see above.\necho "$$" >"$FAKE_PID_FILE"\nexec sh "$@"\n' >"$tmp/pidsh/sh"
cat >"$tmp/fakelock/ls" <<EOF
#!/bin/sh
# TEST fake ls, see above; and ls -A of what FAKE_LS_FAIL matches fails, as on a read error,
# and so does ls -ldn of what FAKE_LS_EIO matches.
for last; do :; done
case "\$1:\$last" in -A:\${FAKE_LS_FAIL:-/nonexistent})
    echo "ls: TEST: cannot open directory '\$last': Input/output error" >&2
    exit 2
    ;;
esac
case "\$1:\$last" in -ldn:\${FAKE_LS_EIO:-/nonexistent})
    echo "ls: cannot access '\$last': Input/output error" >&2
    exit 2
    ;;
esac
case "\$1:\$last" in -ldn:\${FAKE_LS_HOLD:-/nonexistent})
    : >"\$FAKE_HOLD_GO.at"
    i=0
    while [ ! -e "\$FAKE_HOLD_GO" ] && [ "\$i" -lt 600 ]; do
        "$(command -v sleep)" 0.1
        i=\$((i + 1))
    done
    ;;
esac
exec "$real_ls" "\$@"
EOF
# A sh that expands no pattern (sh -f), as one whose caller turned pathname expansion off.
mkdir "$tmp/noglob"
printf '#!/bin/sh\n# TEST sh without pathname expansion.\nexec sh -f "$@"\n' >"$tmp/noglob/sh"
# A fake rm and a fake rmdir: the real ones; but what FAKE_RM_FAIL, or FAKE_RMDIR_FAIL,
# matches (a pattern) is left where it is, with an error, as in a directory that does not
# let go of what it holds, or of a mount point. Before it removes what FAKE_RM_TERM matches,
# rm sends the signal FAKE_SIGNAL (TERM by default) to the installer.
mkdir "$tmp/fakerm"
for t in rm rmdir; do
    cat >"$tmp/fakerm/$t" <<EOF
#!/bin/sh
# TEST fake $t, see above.
for last; do :; done
case $t:\$last in rm:\${FAKE_RM_TERM:-/nonexistent}) kill -"\${FAKE_SIGNAL:-TERM}" "\$PPID" ;; esac
case $t:\$last in rm:\${FAKE_RM_FAIL:-/nonexistent} | rmdir:\${FAKE_RMDIR_FAIL:-/nonexistent})
    echo "$t: TEST: cannot remove '\$last': Device or resource busy" >&2
    exit 1
    ;;
esac
exec "$(command -v "$t")" "\$@"
EOF
done
# A mkdir and an ssh-keygen that first, on the arguments FAKE_LATE_AT gives after the program's
# name and a colon (a pattern), write FAKE_LATE, a file: another installer's, put there meanwhile.
mkdir "$tmp/late"
for p in mkdir ssh-keygen; do
    cat >"$tmp/late/$p" <<EOF
#!/bin/sh
# TEST fake $p, see above.
case "$p:\$*" in \${FAKE_LATE_AT:-none}) echo late >"\$FAKE_LATE" ;; esac
exec "$(command -v "$p")" "\$@"
EOF
    chmod 0755 "$tmp/late/$p"
done
chmod 0755 "$tmp/fakemv/mv" "$tmp/tarcut/tar" "$tmp/plantlink/readlink" "$tmp/keepchmod/chmod" "$tmp/uidls/ls" "$tmp/openmkdir/mkdir" \
    "$tmp/fakeln/ln" "$tmp/fakelock/mkdir" "$tmp/fakelock/ls" "$tmp/pidsh/sh" "$tmp/noglob/sh" "$tmp/fakerm/rm" "$tmp/fakerm/rmdir"


# ── Cases ────────────────────────────────────────────────────────────────────
# run <label> <releases URL> [VAR=value ...]: the installer (arguments in $ARGS), its exit
# status in $rc, its output in $tmp/<label>.log; HOME=$tmp/home-<label> ($home), made 0755
# when missing (the installer makes nothing above HOME); the commands in $dir
# ($home/.local/bin), the versions in $ldir ($home/.local/lib/x0ne). The PATH is $tmp/nogh
# unless PATH= is given. SH is the shell that runs it.
ARGS=
SH='sh'
run() {
    label=$1 site=$2
    shift 2
    home="$tmp/home-$label"
    dir="$home/.local/bin"
    ldir="$home/.local/lib/x0ne"
    [ -d "$home" ] || mkdir -m 0755 "$home"
    rc=0
    # shellcheck disable=SC2086 # ARGS is split on purpose
    env PATH="$tmp/nogh" HOME="$home" X0NE_ENGINE_RELEASES_URL="$site" CURL_CA_BUNDLE="$tmp/cert.pem" \
        FAKE_UNAME_S=Linux FAKE_UNAME_M=x86_64 "$@" "$SH" "$installer" $ARGS >"$tmp/$label.log" 2>&1 || rc=$?
}
# left <home>: true if the installer left anything of its own under <home>: its lock in
# ~/.local, a work directory in ~/.local/lib/x0ne, a link it was making in a release's
# directory or in ~/.local/bin.
lockname=.x0ne-install.lock
left() {
    for f in "$1/.local/$lockname" "$1"/.local/lib/x0ne/.install.* "$1"/.local/lib/x0ne/v*/.x0ne-new.* "$1"/.local/bin/.x0ne-link.*; do
        if [ -e "$f" ] || [ -L "$f" ]; then return 0; fi
    done
    # And under a release's proxy/, where a file gets its name the same way.
    [ -d "$1/.local/lib/x0ne" ] || return 1
    [ -n "$(find "$1/.local/lib/x0ne" -name '.x0ne-new.*' 2>/dev/null)" ]
}
# mode <path>: its permissions as ls shows them (drwxr-xr-x), "missing" if it does not exist.
mode() {
    if [ -e "$1" ] || [ -L "$1" ]; then
        # shellcheck disable=SC2012 # one known path, no name parsing
        ls -ld "$1" | cut -c1-10
    else
        echo missing
    fi
}
# elf <file>: true if it starts with the ELF magic (7f 45 4c 46).
# shellcheck disable=SC2317 # called through check
elf() {
    [ "$(od -An -tx1 -N4 "$1" | tr -d ' \n')" = 7f454c46 ]
}
# linked <~/.local/bin> <tag>: true when each of the three commands there is a link whose
# text, read whole (a . after what readlink prints keeps a line feed that would end it), is
# ../lib/x0ne/<tag>/<name>, and leads to a regular file that can run (a directory there can
# be searched, which -x alone takes for the same).
linked() {
    for lk_l in $links; do
        lk_to=$(readlink "$1/$lk_l" 2>/dev/null && echo .) || return 1
        [ "$lk_to" = "$(printf '../lib/x0ne/%s/%s\n.' "$2" "$lk_l")" ] && [ -f "$1/$lk_l" ] && [ -x "$1/$lk_l" ] || return 1
    done
}
# try <label> <installed|refused> <line> <releases URL> [VAR=value ...]: run, then the
# outcome, its exit status and <line> printed. installed: the four binaries regular files in
# $ldir/<tag> (v$version, or $TAG_WANT), of mode 0755, the three commands links to them as
# ../lib/x0ne/<tag>/<name>. Either: nothing of the installer's own left under HOME.
TAG_WANT=
try() {
    label=$1 want=$2 line=$3 site=$4
    shift 4
    run "$label" "$site" "$@"
    got=refused
    [ ! -e "$dir/x0ne-engine" ] || got=installed
    good=1
    [ "$got" = "$want" ] || good=0
    case "$want:$rc" in
        installed:0 | refused:[1-9]*) ;;
        *) good=0 ;;
    esac
    if [ "$want" = installed ]; then
        t=${TAG_WANT:-v$version}
        for b in $bins; do [ -f "$ldir/$t/$b" ] && [ ! -L "$ldir/$t/$b" ] && [ -x "$ldir/$t/$b" ] || good=0; done
        linked "$dir" "$t" || good=0
        [ "$(mode "$ldir/$t")" = drwxr-xr-x ] || good=0
    fi
    ! left "$home" || good=0
    grep -qF -e "$line" "$tmp/$label.log" || good=0
    if [ "$good" = 1 ]; then
        ok "$label: $got, $(grep -F -e "$line" "$tmp/$label.log" | head -n 1 | cut -c1-110)"
    else
        ko "$label: $got (exit $rc), expected $want and \"$line\""
        sed 's/^/      /' "$tmp/$label.log"
    fi
}
# check <label> <condition text> <command...>: one more assertion on a case.
check() {
    label=$1 what=$2
    shift 2
    if "$@"; then ok "$label: $what"; else ko "$label: $what"; fi
}
# untouched: since $tmp/requests was emptied, the archive was not requested, and no
# x0ne-engine of a refused release ever ran.
# shellcheck disable=SC2317 # called through check
untouched() {
    ! grep -qF -e "/$asset" "$tmp/requests" && [ ! -e "$tmp/canary" ]
}
shells="sh"
if command -v bash >/dev/null 2>&1; then shells="sh bash"; fi

# ── docs/BRANCHING.md step 7, the maintainer signs SHA256SUMS: replayed ───────
# The TEST key signs; a fake gh keeps the draft release in a directory, a fake git names
# the tag's commit; the checkout is a directory whose install.sh pins the TEST key.
fake_commit=0123456789abcdef0123456789abcdef01234567
mkdir "$tmp/checkout" "$tmp/ghm" "$tmp/git" "$tmp/drafts"
cp "$installer" "$tmp/checkout/install.sh"
printf '%s\n' "dev@x0ne.co namespaces=\"x0ne-engine-release\" $(cut -d ' ' -f 1-2 "$tmp/keys/release.pub")" >"$tmp/allowed-test"
cat >"$tmp/git/git" <<'GIT'
#!/bin/sh
# TEST fake git: the commit of the tag FAKE_TAG, and nothing else.
if [ "$*" = "rev-parse --verify $FAKE_TAG^{commit}" ]; then
    echo "$FAKE_COMMIT"
    exit 0
fi
echo "fake git: unexpected: $*" >&2
exit 1
GIT
cat >"$tmp/ghm/gh" <<'GH'
#!/bin/sh
# TEST fake gh of docs/BRANCHING.md step 7: the draft release is the directory FAKE_DRAFT;
# nothing reaches GitHub. FAKE_GH_VERIFY is the exit status of the attestation check.
echo "gh $*" >>"$FAKE_GH_LOG"
die() {
    echo "fake gh: $*" >&2
    exit 1
}
case "$1 ${2:-}" in
    "--version ") echo "gh version $FAKE_GH_VERSION (fake)" ;;
    "release download")
        [ "$3" = "$FAKE_TAG" ] && [ "$4" = -R ] && [ "$5" = "$FAKE_REPO" ] || die "unexpected: $*"
        shift 5
        pats= dir=
        while [ $# -ge 2 ]; do
            case "$1" in
                --pattern) pats="$pats $2" ;;
                --dir) dir=$2 ;;
                *) die "unexpected: $1" ;;
            esac
            shift 2
        done
        [ $# = 0 ] && [ -d "$dir" ] && [ -n "$pats" ] || die "unexpected arguments"
        for p in $pats; do
            [ -f "$FAKE_DRAFT/$p" ] || die "no assets match the file pattern $p"
            [ ! -e "$dir/$p" ] || die "$dir/$p already exists"
            cp "$FAKE_DRAFT/$p" "$dir/$p"
        done
        ;;
    "release upload")
        [ $# = 6 ] && [ "$3" = "$FAKE_TAG" ] && [ "$4" = -R ] && [ "$5" = "$FAKE_REPO" ] || die "unexpected: $*"
        name=${6##*/}
        [ ! -e "$FAKE_DRAFT/$name" ] || die "asset under the same name already exists: $name"
        cp "$6" "$FAKE_DRAFT/$name"
        # FAKE_SWAP: who controls the draft's assets replaces both files once the signature is up.
        [ -z "$FAKE_SWAP" ] || cp "$FAKE_SWAP/SHA256SUMS" "$FAKE_SWAP/SHA256SUMS.sig" "$FAKE_DRAFT/"
        ;;
    "attestation verify")
        echo "attested sha256=$(python3 -I -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$3")" >>"$FAKE_GH_LOG"
        [ "$FAKE_GH_VERIFY" = 0 ] || die "attestation verification failed"
        ;;
    *) die "unexpected: $*" ;;
esac
GH
chmod 0755 "$tmp/git/git" "$tmp/ghm/gh"
# Drafts: the good one; the list of another release; a pair signed for this tag but not
# the one the maintainer signs (an older signed list), which verifies on its own.
r="$tmp/drafts/good/v$version"
mkdir -p "$r"
printf 'TEST asset GOOD\n' >"$r/x0ne-engine-test.txt"
sums "$r" x0ne-engine-test.txt
rm "$r/x0ne-engine-test.txt"
r="$tmp/drafts/other-release/v0.0.1-test"
mkdir -p "$r"
printf 'TEST asset OTHER\n' >"$r/x0ne-engine-test.txt"
sums "$r" x0ne-engine-test.txt
rm "$r/x0ne-engine-test.txt"
r="$tmp/drafts/swap/v$version"
mkdir -p "$r"
printf 'TEST asset SWAPPED\n' >"$r/x0ne-engine-test.txt"
sums "$r" x0ne-engine-test.txt
rm "$r/x0ne-engine-test.txt"
sign "$r"
if ssh-keygen -Y verify -f "$tmp/allowed-test" -I dev@x0ne.co -n x0ne-engine-release \
    -s "$r/SHA256SUMS.sig" <"$r/SHA256SUMS" >/dev/null 2>&1; then
    ok "step 7: the swapped pair verifies on its own, with the first line of v$version"
else
    ko "step 7: the swapped pair does not verify on its own"
fi
# step7 <label> <draft> <passes|unsigned|stops> <line> [VAR=value ...]: the block with sh and
# bash, against a copy of <draft>, and <line> in its output. passes: exit 0, gh called in the
# order of the procedure, the attested file is the draft's list, the uploaded signature the
# TEST key's over it. unsigned: exit not 0, no signature made, nothing uploaded.
step7() {
    label=$1 src=$2 want=$3 line=$4
    shift 4
    for shell in $shells; do
        run7=$label.$shell draft=$tmp/draft-$label.$shell
        rm -rf "$draft"
        cp -R "$src" "$draft"
        mkdir -p "$tmp/s7-$run7" "$tmp/home-$run7"
        rc=0
        (cd "$tmp/checkout" && env PATH="$tmp/ghm:$tmp/git:$tmp/nogh" HOME="$tmp/home-$run7" \
            TMPDIR="$tmp/s7-$run7" FAKE_GH_LOG="$tmp/$run7.gh" FAKE_DRAFT="$draft" FAKE_TAG="v$version" \
            FAKE_REPO="$repo" FAKE_COMMIT="$fake_commit" FAKE_GH_VERSION=2.102.0 FAKE_GH_VERIFY=0 \
            FAKE_SWAP= "$@" "$shell" "$tmp/step7.sh") >"$tmp/$run7.log" 2>&1 || rc=$?
        sigs=$(find "$tmp/s7-$run7" "$draft" -name '*.sig' | wc -l | tr -d ' ')
        calls=$(awk '/^gh / { printf "%s%s", s, ($2 == "--version" ? $2 : $2 " " $3); s = ", " }' "$tmp/$run7.gh")
        good=1
        grep -qF -e "$line" "$tmp/$run7.log" || good=0
        case "$want" in
            passes)
                att=$(grep '^gh attestation verify ' "$tmp/$run7.gh" || true)
                case "$(printf '%s\n' "$att" | cut -d ' ' -f 4)" in "$tmp/s7-$run7"/*/SHA256SUMS) ;; *) good=0 ;; esac
                [ "$rc" = 0 ] &&
                    [ "$calls" = "--version, release download, attestation verify, release upload, release download" ] &&
                    [ "$(printf '%s\n' "$att" | cut -d ' ' -f 5-)" = "$want_att" ] &&
                    grep -qx "attested sha256=$(sha "$src/SHA256SUMS")" "$tmp/$run7.gh" &&
                    ssh-keygen -Y verify -f "$tmp/allowed-test" -I dev@x0ne.co -n x0ne-engine-release \
                        -s "$draft/SHA256SUMS.sig" <"$src/SHA256SUMS" >/dev/null 2>&1 || good=0
                ;;
            unsigned) [ "$rc" != 0 ] && [ "$sigs" = 0 ] && ! grep -q '^gh release upload' "$tmp/$run7.gh" || good=0 ;;
            *) [ "$rc" != 0 ] || good=0 ;;
        esac
        if [ "$good" = 1 ]; then
            ok "$label ($shell): exit $rc, $sigs signature(s), gh: $calls; $(grep -F -e "$line" "$tmp/$run7.log" | head -n 1 | cut -c1-70)"
        else
            ko "$label ($shell): exit $rc, $sigs signature(s), gh: $calls; expected it $want with \"$line\""
            sed 's/^/      /' "$tmp/$run7.log" "$tmp/$run7.gh"
        fi
    done
}
want_att="--repo $repo --signer-workflow $repo/.github/workflows/release.yml --source-ref refs/tags/v$version --source-digest $fake_commit --deny-self-hosted-runners"
if ! block "$root/docs/BRANCHING.md" 'ssh-keygen -Y sign' >"$tmp/step7.block"; then
    ko "docs/BRANCHING.md: no sh block with ssh-keygen -Y sign"
else
    # shellcheck disable=SC2088 # the literal text of the block
    if [ "$(grep -c '^ *tag=vX\.Y\.Z$' "$tmp/step7.block")" = 1 ] &&
        [ "$(grep -c -F -e '~/.ssh/x0ne_signing' "$tmp/step7.block")" = 1 ]; then
        sed -e "s|^\( *\)tag=vX\.Y\.Z\$|\1tag=v$version|" -e "s|~/\.ssh/x0ne_signing|$tmp/keys/release|" \
            "$tmp/step7.block" >"$tmp/step7.sh"
        ok "docs/BRANCHING.md step 7: tag=vX.Y.Z and ~/.ssh/x0ne_signing, once each, replaced by v$version and the TEST key"
        step7 step7 "$tmp/drafts/good/v$version" passes 'Good "x0ne-engine-release" signature for dev@x0ne.co'
        step7 step7-attestation-refused "$tmp/drafts/good/v$version" unsigned "attestation verification failed" FAKE_GH_VERIFY=1
        step7 step7-other-release "$tmp/drafts/other-release/v0.0.1-test" unsigned \
            "SHA256SUMS is not the list of v$version: # x0ne-Engine v0.0.1-test"
        step7 step7-swapped-after-upload "$tmp/drafts/good/v$version" stops "differ" FAKE_SWAP="$tmp/drafts/swap/v$version"
        step7 step7-gh-2.101 "$tmp/drafts/good/v$version" unsigned "gh 2.102.0 or later is required" FAKE_GH_VERSION=2.101.0
        check step7-gh-2.101 "gh was asked nothing but its version" sh -c "[ \"\$(cat '$tmp/step7-gh-2.101.sh.gh')\" = 'gh --version' ]"
    else
        ko "docs/BRANCHING.md step 7: not one tag=vX.Y.Z line and one ~/.ssh/x0ne_signing"
    fi
fi


# --uninstall does not ask what the platform is: it runs with the tools of this system,
# busybox's where there is no glibc loader. It goes by the receipt an install leaves in each
# release's directory: the SHA-256 and the name of each of its eight files, as a line of
# SHA256SUMS has them, then the text of its three links. On layouts made by hand as an
# install makes them (by_hand): what a receipt lists is removed, and nothing else.
# by_hand <label> [<tag>]: HOME=$tmp/home-<label> ($h) with the release <tag> (v1.2.3) in
# $hr, its eight files, its receipt (0600), and the three commands, links to them.
by_hand() {
    h="$tmp/home-$1"
    hr="$h/.local/lib/x0ne/${2:-v1.2.3}"
    (umask 022 && mkdir -p "$hr" "$h/.local/bin")
    for f in $bins $docs; do echo "$f" >"$hr/$f"; done
    (umask 077 && receipt_of "$hr" "${2:-v1.2.3}" >"$hr/$receipt")
    for l in $links; do ln -s "../lib/x0ne/${2:-v1.2.3}/$l" "$h/.local/bin/$l"; done
}
# by_hand_run <label> [VAR=value ...]: --uninstall in that HOME; its exit status in $rc, its
# output in $tmp/<label>.log.
by_hand_run() {
    bh_label=$1
    shift
    rc=0
    env PATH="$tmp/nogh" HOME="$tmp/home-$bh_label" "$@" sh "$installer" --uninstall >"$tmp/$bh_label.log" 2>&1 || rc=$?
}
# intact <home> [<tag>]: the three commands, the eight files and the receipt as by_hand made
# them, and no lock: nothing was removed.
# shellcheck disable=SC2317 # called through check
intact() {
    for l in $links; do [ "$(readlink "$1/.local/bin/$l")" = "../lib/x0ne/${2:-v1.2.3}/$l" ] || return 1; done
    for f in $bins $docs; do [ "$(cat "$1/.local/lib/x0ne/${2:-v1.2.3}/$f")" = "$f" ] || return 1; done
    [ ! -e "$1/.local/$lockname" ]
}
# With a file of the user's in the release's directory: the eight files and the commands
# removed, the directory kept for that file, its receipt with it, which is said, exit 0;
# then, that file gone, all of it removed.
by_hand uninstall-by-hand
echo notes >"$hr/notes.txt"
by_hand_run uninstall-by-hand
check uninstall-by-hand "exit $rc with this system's tools: the eight files and the commands removed, notes.txt kept, the directory and its receipt kept and said" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$hr' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt notes.txt ' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qF 'Kept $hr: it is not empty (its receipt stays' '$tmp/uninstall-by-hand.log' && grep -qF 'Kept $h/.local/lib/x0ne: it is not empty.' '$tmp/uninstall-by-hand.log' && ! grep -qF 'could not be removed' '$tmp/uninstall-by-hand.log' && [ ! -e '$h/.local/$lockname' ]"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/uninstall-by-hand.log"
rm -f "$hr/notes.txt"
by_hand_run uninstall-by-hand
check uninstall-by-hand "then, that file gone: exit $rc, the receipt, the release's directory and ~/.local/lib/x0ne removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && grep -qF 'Removed $hr' '$tmp/uninstall-by-hand.log' && [ ! -e '$h/.local/$lockname' ]"
# What x0ne keeps for its user, the API key and x0ne-proxy's memory of x0ne's log, under
# ~/.config and ~/.local/state or where XDG_CONFIG_HOME and XDG_STATE_HOME say: kept as they
# are, named with their places in the last sentence, which proposes to remove the key and not
# that memory. Nothing of them is opened: their directories, closed to an ordinary user while
# --uninstall runs, bring no word and no failure, and no other line of the script names them.
by_hand uninstall-keeps-yours
yours="$h/.config/x0ne/key $h/.local/state/x0ne/log-memory/log-memory-m-0a1b2c3d.note $h/xdg-config/x0ne/key $h/xdg-state/x0ne/log-memory/log-memory-m-0a1b2c3d.note"
for f in $yours; do (umask 077 && mkdir -p "${f%/*}" && echo "TEST $f" >"$f"); done
yours_dirs="$h/.config/x0ne $h/.local/state/x0ne $h/xdg-config/x0ne $h/xdg-state/x0ne"
cat >"$tmp/keeps-yours.want" <<'EOT'
Kept the model cache ($X0NE_ENGINE_HOME, default ~/.cache/x0ne-engine), the
session logs ($XDG_STATE_HOME/x0ne-engine, default ~/.local/state/x0ne-engine)
and your x0ne API key ($XDG_CONFIG_HOME/x0ne/key, default ~/.config/x0ne/key),
to remove by hand if you wish, and x0ne-proxy's memory of x0ne's log
($XDG_STATE_HOME/x0ne/log-memory, default ~/.local/state/x0ne/log-memory), by
which it notices a log that went back.
EOT
# shellcheck disable=SC2086 # names without a space, one a word
chmod 0000 $yours_dirs
by_hand_run uninstall-keeps-yours XDG_CONFIG_HOME="$h/xdg-config" XDG_STATE_HOME="$h/xdg-state"
# shellcheck disable=SC2086 # the same
chmod 0700 $yours_dirs
tail -n 6 "$tmp/uninstall-keeps-yours.log" >"$tmp/keeps-yours.got"
check uninstall-keeps-yours "exit $rc: the API key and the log memory named, with their places, in the last sentence" \
    sh -c "[ '$rc' = 0 ] && cmp -s '$tmp/keeps-yours.want' '$tmp/keeps-yours.got'"
cmp -s "$tmp/keeps-yours.want" "$tmp/keeps-yours.got" || sed 's/^/      /' "$tmp/keeps-yours.got"
kept_yours=1
for f in $yours; do [ "$(cat "$f")" = "TEST $f" ] || kept_yours=0; done
check uninstall-keeps-yours "both kept as they were, under HOME and where XDG says, the install removed, no failure said" \
    sh -c "[ '$kept_yours' = 1 ] && [ ! -e '$h/.local/lib/x0ne' ] && ! grep -qi -e 'denied' -e 'cannot' -e 'could not' '$tmp/uninstall-keeps-yours.log'"
sed -e '/^ *say "Kept the model cache /d' -e '/^ *#/d' "$under_test" |
    grep -n -e 'XDG_' -e '[.]config' -e 'log-memory' -e 'local/state' >"$tmp/keeps-yours.others" || true
check uninstall-keeps-yours "no other line of install.sh names either" [ ! -s "$tmp/keeps-yours.others" ]
# The same layout as an install with x0ne-proxy leaves it. by_hand_proxy <label>: by_hand, and
# in $hr an x0ne-proxy and, under proxy/, a file and pins/ with one image (its pins.toml, a
# model's reference); the receipt lists them, each with its SHA-256, before the links.
by_hand_proxy() {
    by_hand "$1"
    (umask 022 && mkdir -p "$hr/proxy/pins/x0ne-cvm-0.0.1/model_a")
    bhp="proxy/README.md proxy/pins/x0ne-cvm-0.0.1/pins.toml proxy/pins/x0ne-cvm-0.0.1/model_a/reference.json"
    for f in $pbin $bhp; do echo "$f" >"$hr/$f"; done
    (umask 077 && {
        for f in $bins $docs $pbin $bhp; do printf '%s  %s\n' "$(sha "$hr/$f")" "$f"; done
        for l in $links; do printf '../lib/x0ne/v1.2.3/%s\n' "$l"; done
    } >"$hr/$receipt")
}
by_hand_proxy uninstall-by-hand-proxy
by_hand_run uninstall-by-hand-proxy
check uninstall-by-hand-proxy "exit $rc with this system's tools: the eight files, x0ne-proxy, what the receipt lists under proxy/ and the directories there, the receipt, the commands and ~/.local/lib/x0ne removed; nothing said kept" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && ! grep -q '^Kept /' '$tmp/uninstall-by-hand-proxy.log' && grep -qxF 'Removed $hr' '$tmp/uninstall-by-hand-proxy.log' && [ ! -e '$h/.local/$lockname' ]"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/uninstall-by-hand-proxy.log"
# A receipt of the eight files alone, as an install left before x0ne-proxy came with x0ne
# Engine: gone by as it was. And with an x0ne-proxy and a proxy/ beside the eight that such a
# receipt does not list: what no receipt lists is kept, the directory with it, and said.
by_hand uninstall-receipt-of-eight
by_hand_run uninstall-receipt-of-eight
check uninstall-receipt-of-eight "exit $rc: the eight files, the receipt, the commands and the directories removed, nothing said kept" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && ! grep -q '^Kept /' '$tmp/uninstall-receipt-of-eight.log' && grep -qxF 'Removed $hr' '$tmp/uninstall-receipt-of-eight.log'"
by_hand uninstall-receipt-of-eight-beside
(umask 022 && mkdir -p "$hr/proxy/pins/x0ne-cvm-0.0.1")
echo yours >"$hr/$pbin"
echo yours >"$hr/proxy/pins/x0ne-cvm-0.0.1/pins.toml"
by_hand_run uninstall-receipt-of-eight-beside
check uninstall-receipt-of-eight-beside "exit $rc: an x0ne-proxy and a proxy/ that the receipt does not list kept as they were, the directory and its receipt with them, and said; the eight files and the commands removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(cat '$hr/$pbin')\" = yours ] && [ \"\$(cat '$hr/proxy/pins/x0ne-cvm-0.0.1/pins.toml')\" = yours ] && [ \"\$(ls -A '$hr' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt proxy x0ne-proxy ' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qF 'Kept $hr: it is not empty (its receipt stays' '$tmp/uninstall-receipt-of-eight-beside.log'"
# A release's directory without a receipt (made by hand, or by another program): nothing in
# it is removed on the word of its names, nor the commands that lead into it; each is named.
by_hand uninstall-no-receipt
rm -f "$hr/$receipt"
by_hand_run uninstall-no-receipt
check uninstall-no-receipt "exit $rc: the eight files and the three commands kept, the directory and each command named; nothing removed" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Kept $hr: it has no receipt of this script ($receipt, a regular file of yours that you alone can write); nothing in it is removed' '$tmp/uninstall-no-receipt.log' && [ \"\$(grep -c '^Kept $h/.local/bin/x0ne.*: no receipt of this script in $hr lists it' '$tmp/uninstall-no-receipt.log')\" = 3 ] && ! grep -q '^Removed ' '$tmp/uninstall-no-receipt.log' && [ \"\$(ls -A '$hr' | wc -l | tr -d ' ')\" = 8 ]"
rc=0
(umask 077 && receipt_of "$hr" v1.2.3 >"$hr/$receipt") || rc=$?
check uninstall-no-receipt "(as by_hand left it but for the receipt, put back)" intact "$h"
# A receipt proves nothing under a name that is not a release's (no v, two numbers, a word,
# a final -): such a directory is not this script's to look into, with a receipt or without,
# nor the commands that lead into it. Nothing removed, nothing said of them.
for t in 1.2.3 v1.2 v_notes v1.2.3-; do
    by_hand "uninstall-name-$t" "$t"
    by_hand_run "uninstall-name-$t"
    check "uninstall-name-$t" "exit $rc: a directory named $t and its receipt are not looked into; its three commands are kept, each named" \
        sh -c "[ '$rc' = 0 ] && ! grep -q '^Removed ' '$tmp/uninstall-name-$t.log' && ! grep -qF '$hr' '$tmp/uninstall-name-$t.log' && [ \"\$(grep -c '^Kept $h/.local/bin/x0ne.*: its link is not one this script makes' '$tmp/uninstall-name-$t.log')\" = 3 ]"
    check "uninstall-name-$t" "the commands, the eight files and the receipt as they were, no lock left" intact "$h" "$t"
done
# A receipt that is not a regular file of the user's that the user alone can write (one its
# group or others can write; a link to a receipt elsewhere; a directory) proves nothing:
# nothing is removed, and the directory is named.
for k in others group link dir; do
    by_hand "uninstall-receipt-$k"
    case $k in
        others) chmod 0606 "$hr/$receipt" ;;
        group) chmod 0620 "$hr/$receipt" ;;
        link) mv "$hr/$receipt" "$tmp/receipt-elsewhere" && ln -s "$tmp/receipt-elsewhere" "$hr/$receipt" ;;
        dir) rm -f "$hr/$receipt" && mkdir "$hr/$receipt" ;;
    esac
    by_hand_run "uninstall-receipt-$k"
    check "uninstall-receipt-$k" "exit $rc: nothing removed, the directory named for its receipt" \
        sh -c "[ '$rc' = 0 ] && grep -qF 'Kept $hr: it has no receipt of this script' '$tmp/uninstall-receipt-$k.log' && ! grep -q '^Removed ' '$tmp/uninstall-receipt-$k.log' && [ \"\$(cat '$hr/x0ne')\" = x0ne ] && [ -L '$h/.local/bin/x0ne' ] && [ -L '$h/.local/bin/x0ne-engine-proxy' ] && [ ! -e '$h/.local/$lockname' ]"
done
# What a receipt does not list stays, and is named: a file changed since (another SHA-256),
# a link under the name of a file, to a file of the same bytes elsewhere (no regular file),
# a directory under such a name. What it lists is removed. Nothing fails: exit 0.
by_hand uninstall-not-listed
cp "$hr/x0ne-engine-cloud" "$tmp/same-bytes"
{ echo changed >"$hr/LICENSE" && rm -f "$hr/x0ne-engine-cloud" && ln -s "$tmp/same-bytes" "$hr/x0ne-engine-cloud" && rm -f "$hr/NOTICE" && mkdir "$hr/NOTICE" && echo yours >"$hr/NOTICE/file"; } || true
by_hand_run uninstall-not-listed
check uninstall-not-listed "exit $rc: LICENSE (changed), x0ne-engine-cloud (a link to the same bytes) and NOTICE (a directory) kept and named, with the receipt; the five others and the commands removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$hr' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt LICENSE NOTICE x0ne-engine-cloud ' ] && [ \"\$(cat '$hr/LICENSE')\" = changed ] && [ -L '$hr/x0ne-engine-cloud' ] && [ \"\$(cat '$tmp/same-bytes')\" = x0ne-engine-cloud ] && [ \"\$(cat '$hr/NOTICE/file')\" = yours ] && [ \"\$(grep -c '^Kept $hr/.*: it is not the file its receipt lists' '$tmp/uninstall-not-listed.log')\" = 3 ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && ! grep -qF 'could not be removed' '$tmp/uninstall-not-listed.log'"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/uninstall-not-listed.log"
# A command whose link was changed since (another release's name, which no receipt lists):
# kept and named; the release and the two other commands removed.
by_hand uninstall-link-not-listed
{ rm -f "$h/.local/bin/x0ne-engine" && ln -s ../lib/x0ne/v9.9.9/x0ne-engine "$h/.local/bin/x0ne-engine"; } || true
by_hand_run uninstall-link-not-listed
check uninstall-link-not-listed "exit $rc: the link into v9.9.9 kept and named; the release and the two other commands removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(readlink '$h/.local/bin/x0ne-engine')\" = ../lib/x0ne/v9.9.9/x0ne-engine ] && [ \"\$(ls -A '$h/.local/bin')\" = x0ne-engine ] && grep -qF 'Kept $h/.local/bin/x0ne-engine: no receipt of this script in $h/.local/lib/x0ne/v9.9.9 lists it' '$tmp/uninstall-link-not-listed.log' && [ ! -e '$h/.local/lib/x0ne' ]"
# Each release's directory is held as the four directories are, before anything in it, or
# any command that leads into it, is removed: one its group or others can write is given
# chmod go-w, which is said; one that is not yours (a fake ls shows uid 4242, as a mount
# made with uid= would; as root, a real chown) stops the uninstall, nothing removed.
by_hand uninstall-release-open
chmod 0777 "$hr"
by_hand_run uninstall-release-open
check uninstall-release-open "exit $rc: the release's directory given chmod go-w, said; then all of it removed" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Removed the write permission of group and others on $hr (chmod go-w; it was drwxrwxrwx)' '$tmp/uninstall-release-open.log' && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ]"
by_hand uninstall-release-foreign
by_hand_run uninstall-release-foreign PATH="$tmp/uidls:$tmp/nogh" FAKE_LS_FOREIGN="$hr"
check uninstall-release-foreign "refused (exit $rc): the release's directory is not yours (uid 4242); nothing removed" \
    sh -c "[ '$rc' = 1 ] && grep -qF '$hr belongs to uid 4242' '$tmp/uninstall-release-foreign.log' && grep -qF 'Nothing was removed.' '$tmp/uninstall-release-foreign.log' && ! grep -q '^Removed ' '$tmp/uninstall-release-foreign.log'"
check uninstall-release-foreign "the commands, the eight files and the receipt as they were, no lock left" intact "$h"
if [ "$(id -u)" = 0 ]; then
    by_hand uninstall-release-chown
    chown 4242 "$hr"
    by_hand_run uninstall-release-chown
    check uninstall-release-chown "refused (exit $rc): the release's directory belongs to uid 4242; nothing removed" \
        sh -c "[ '$rc' = 1 ] && grep -qF '$hr belongs to uid 4242' '$tmp/uninstall-release-chown.log' && grep -qF 'Nothing was removed.' '$tmp/uninstall-release-chown.log'"
    check uninstall-release-chown "the commands, the eight files and the receipt as they were, no lock left" intact "$h"
    # A receipt that is another account's (left there while the directory was open): nothing removed.
    by_hand uninstall-receipt-chown
    chown 4242 "$hr/$receipt"
    by_hand_run uninstall-receipt-chown
    check uninstall-receipt-chown "exit $rc: a receipt of uid 4242 proves nothing: nothing removed, the directory named" \
        sh -c "[ '$rc' = 0 ] && grep -qF 'Kept $hr: it has no receipt of this script' '$tmp/uninstall-receipt-chown.log' && ! grep -q '^Removed ' '$tmp/uninstall-receipt-chown.log' && [ -L '$h/.local/bin/x0ne' ]"
fi
# A name that cannot be examined is never taken for one that is not there: ls -ldn failing
# on it for another reason than "No such file or directory" (a fake ls, as on a read error)
# stops the uninstall before anything is removed, whatever the name is: the release's
# directory, a command, ~/.local/lib (which a test could take for missing, and the commands
# would go alone), a file of the release, its receipt.
for k in release command lib file receipt; do
    by_hand "uninstall-unexaminable-$k"
    case $k in
        release) at=$hr ;;
        command) at=$h/.local/bin/x0ne-engine ;;
        lib) at=$h/.local/lib ;;
        file) at=$hr/NOTICE ;;
        receipt) at=$hr/$receipt ;;
    esac
    by_hand_run "uninstall-unexaminable-$k" PATH="$tmp/fakelock:$tmp/nogh" FAKE_LS_EIO="$at"
    check "uninstall-unexaminable-$k" "refused (exit $rc): $at cannot be examined, ls's words given; nothing removed" \
        sh -c "[ '$rc' = 1 ] && grep -qF '$at cannot be examined (ls: cannot access' '$tmp/uninstall-unexaminable-$k.log' && grep -qF 'Input/output error): whether it is there is not known. Nothing was removed.' '$tmp/uninstall-unexaminable-$k.log' && ! grep -q '^Removed ' '$tmp/uninstall-unexaminable-$k.log'"
    check "uninstall-unexaminable-$k" "the commands, the eight files and the receipt as they were, no lock left" intact "$h"
done
# "No such file or directory" is what ls ends with, not words anywhere in what it says: under
# a HOME whose own name holds them, a read error is a read error still.
by_hand "uninstall-unexaminable-words: No such file or directory"
by_hand_run "uninstall-unexaminable-words: No such file or directory" PATH="$tmp/fakelock:$tmp/nogh" FAKE_LS_EIO="$hr"
# shellcheck disable=SC2016 # the text that sh runs
check uninstall-unexaminable-words "refused (exit $rc) under a HOME named with ls's words for a name that is not there: a read error is not taken for one" \
    sh -c '[ "$1" = 1 ] && grep -qF "Input/output error): whether it is there is not known. Nothing was removed." "$2" && ! grep -q "^Removed " "$2"' sh "$rc" "$tmp/uninstall-unexaminable-words: No such file or directory.log"
check uninstall-unexaminable-words "the commands, the eight files and the receipt as they were, no lock left" intact "$h"
# What cannot be read is not known either (not as root, who reads it all the same): a file
# of the release without r, whose SHA-256 cannot be computed, or the receipt without r,
# stops the uninstall, nothing removed; never kept, or removed, on a guess.
if [ "$(id -u)" != 0 ]; then
    for k in file receipt; do
        by_hand "uninstall-unreadable-$k"
        case $k in
            file) chmod 0000 "$hr/NOTICE" ;;
            receipt) chmod 0000 "$hr/$receipt" ;;
        esac
        by_hand_run "uninstall-unreadable-$k"
        chmod 0600 "$hr/NOTICE" "$hr/$receipt"
        check "uninstall-unreadable-$k" "refused (exit $rc): the $k cannot be read; nothing removed" \
            sh -c "[ '$rc' = 1 ] && grep -qE 'cannot be read \\((sha256sum|cat)\\)\\. Nothing was removed\\.' '$tmp/uninstall-unreadable-$k.log' && ! grep -q '^Removed ' '$tmp/uninstall-unreadable-$k.log'"
        check "uninstall-unreadable-$k" "the commands, the eight files and the receipt as they were, no lock left" intact "$h"
    done
    # A directory of a version that cannot be listed (0300) and holds a file its receipt does
    # not list: that file is kept, and so the directory is not tried at all: its receipt
    # stays with it, and nothing is said to have failed.
    by_hand uninstall-unlistable-kept
    echo changed >"$hr/LICENSE"
    chmod 0300 "$hr"
    by_hand_run uninstall-unlistable-kept
    chmod 0755 "$hr"
    check uninstall-unlistable-kept "exit $rc: LICENSE, changed, kept and named; the receipt kept with it; the seven others and the commands removed" \
        sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$hr' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt LICENSE ' ] && grep -qF 'Kept $hr/LICENSE: it is not the file its receipt lists' '$tmp/uninstall-unlistable-kept.log' && ! grep -qF 'could not be removed' '$tmp/uninstall-unlistable-kept.log' && [ -z \"\$(ls -A '$h/.local/bin')\" ]"
fi
# A line of the receipt is taken whole: without the line of x0ne's link, that command stays,
# though its text begins the line of x0ne-engine's; the rest is removed.
by_hand uninstall-link-line
grep -v '/x0ne$' "$hr/$receipt" >"$tmp/receipt-less" && cat "$tmp/receipt-less" >"$hr/$receipt"
by_hand_run uninstall-link-line
check uninstall-link-line "exit $rc: x0ne, whose link the receipt does not list, kept and named; the two other commands and the eight files removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$h/.local/bin')\" = x0ne ] && grep -qF 'Kept $h/.local/bin/x0ne: no receipt of this script in $hr lists it' '$tmp/uninstall-link-line.log' && [ ! -e '$hr' ]"
# A file of the user's in ~/.local/lib/x0ne itself whose name is a line feed, which $(...)
# drops from what ls prints: that directory holds something all the same, and is kept for
# it, which is said: exit 0, never an empty directory that would not go.
by_hand uninstall-lf-in-lib
lfname=$(printf '\n.')
lfname=${lfname%.}
echo yours >"$h/.local/lib/x0ne/$lfname"
by_hand_run uninstall-lf-in-lib
# shellcheck disable=SC2016 # the text that sh runs
check uninstall-lf-in-lib "exit $rc: the release removed, ~/.local/lib/x0ne kept for the file named by a line feed, and said" \
    sh -c '[ "$1" = 0 ] && grep -qF "Kept $2/.local/lib/x0ne: it is not empty." "$3" && ! grep -qF "could not be removed" "$3" && [ ! -e "$2/.local/lib/x0ne/v1.2.3" ] && [ "$(cat "$4")" = yours ]' sh "$rc" "$h" "$tmp/uninstall-lf-in-lib.log" "$h/.local/lib/x0ne/$lfname"
# The same without a fake: an install moved under a HOME whose path is 4066 bytes long. The
# lock (4092 bytes), ~/.local/lib/x0ne (4082) and the three commands (4095 at most) can be
# reached; the release's directory, v1.2.3-rc.123, is 4096 bytes, one more than the system
# takes: ls lists its name, and nothing can examine it (busybox's ls, which reads each name
# it lists by its whole path, fails at the listing). Refused, nothing removed: never the
# three commands removed and the release left under an exit status of 0.
by_hand uninstall-long-path v1.2.3-rc.123
long_home=$(python3 -I -c '
import sys
p, n = sys.argv[1], int(sys.argv[2])
while n - len(p) > 256:
    p += "/" + "d" * 200
print(p + "/" + "h" * (n - len(p) - 1))' "$tmp/long" 4066)
mkdir -p "${long_home%/*}"
mv "$h" "$long_home"
rc=0
env PATH="$tmp/nogh" HOME="$long_home" sh "$installer" --uninstall >"$tmp/uninstall-long-path.log" 2>&1 || rc=$?
# shellcheck disable=SC2012 # names this script made
long_left=$(cd "$long_home/.local/lib/x0ne" && ls -A v1.2.3-rc.123 | wc -l | tr -d ' ')
long_links=0
for l in $links; do [ ! -L "$long_home/.local/bin/$l" ] || long_links=$((long_links + 1)); done
check uninstall-long-path "refused (exit $rc) under a HOME of ${#long_home} bytes: the release's directory cannot be examined; nothing removed ($long_links commands, $long_left names in the release's directory), no lock left" \
    sh -c "[ '$rc' = 1 ] && [ '${#long_home}' = 4066 ] && grep -qE 'cannot be (examined|searched|listed) ' '$tmp/uninstall-long-path.log' && grep -qF 'Nothing was removed.' '$tmp/uninstall-long-path.log' && ! grep -q '^Removed ' '$tmp/uninstall-long-path.log' && [ '$long_links' = 3 ] && [ '$long_left' = 9 ] && [ ! -e '$long_home/.local/$lockname' ]"
[ "$rc" = 1 ] || cut -c1-300 "$tmp/uninstall-long-path.log" | sed 's/^/      /'
# (Back under a short path: busybox's rm removes nothing it cannot name whole.)
mv "$long_home" "$h"

# An install made by 0.2.0-beta.8 left no receipt: its four binaries are in
# ~/.local/lib/x0ne/bin, its three commands links to them (../lib/x0ne/bin/<name>).
# --uninstall removes it by what stands for its receipt in the script: the SHA-256 of those
# four binaries, taken from the archive of the signed release, and the text of the three
# links. The cases run a copy of the script that has, in place of those four SHA-256, those
# of four files made here (the binaries themselves are 21 MB, and not in this tree); the
# script under test is held to the release's own four above, and removes the release's own
# binaries where ENGINE_ARCHIVE is that release's archive.
# by_hand8 <label>: HOME=$tmp/home-<label> ($h) as 0.2.0-beta.8 left it: $h8, its directory
# of binaries, the three commands.
by_hand8() {
    h="$tmp/home-$1"
    h8="$h/.local/lib/x0ne/bin"
    (umask 022 && mkdir -p "$h8" "$h/.local/bin")
    for b in $bins; do printf 'BETA8 %s\n' "$b" >"$h8/$b"; done
    for l in $links; do ln -s "../lib/x0ne/bin/$l" "$h/.local/bin/$l"; done
}
# by_hand8_run <label> <script> [VAR=value ...]: --uninstall in that HOME by <script>; its
# exit status in $rc, its output in $tmp/<label>.log.
by_hand8_run() {
    bh_label=$1 bh_script=$2
    shift 2
    rc=0
    env PATH="$tmp/nogh" HOME="$tmp/home-$bh_label" "$@" sh "$bh_script" --uninstall >"$tmp/$bh_label.log" 2>&1 || rc=$?
}
by_hand8 fake8
set --
for b in $bins; do set -- "$@" -e "s|$(printf '%s\n' "$beta8_sums" | awk -v b="$b" '$2 == b { print $1 }')  $b\$|$(sha "$h8/$b")  $b|"; done
sed "$@" "$installer" >"$tmp/install-beta8.sh"
if [ "$(awk 'NR == FNR { a[FNR] = $0; n = FNR; next } { m = FNR; if (a[FNR] != $0) d++ } END { print (n == m) ? d + 0 : -1 }' "$installer" "$tmp/install-beta8.sh")" = 4 ]; then
    ok "install.sh under test, for the cases of 0.2.0-beta.8: a copy that differs by the four SHA-256 alone"
else
    ko "install.sh: the four SHA-256 of 0.2.0-beta.8 are not each on a line of their own, once"
fi
# The whole of it: the three commands, the four binaries, their directory, ~/.local/lib/x0ne.
by_hand8 uninstall-beta8
by_hand8_run uninstall-beta8 "$tmp/install-beta8.sh"
check uninstall-beta8 "exit $rc: an install made by 0.2.0-beta.8 removed: its three commands, its four binaries, their directory and ~/.local/lib/x0ne" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qF 'Removed $h/.local/bin/x0ne-engine-proxy' '$tmp/uninstall-beta8.log' && grep -qxF 'Removed $h8' '$tmp/uninstall-beta8.log' && ! grep -q '^Kept /' '$tmp/uninstall-beta8.log' && [ ! -e '$h/.local/$lockname' ]"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/uninstall-beta8.log"
# What is not that install's stays, and is named: a binary changed since (another SHA-256),
# a command that is a file now. The rest goes; the directory, which still holds a name of
# the four, is not tried.
by_hand8 uninstall-beta8-other
{ echo mine >"$h8/x0ne-engine-cloud" && rm -f "$h/.local/bin/x0ne" && echo mine >"$h/.local/bin/x0ne"; } || true
by_hand8_run uninstall-beta8-other "$tmp/install-beta8.sh"
check uninstall-beta8-other "exit $rc: x0ne-engine-cloud (changed) and the command x0ne (a file) kept and named; the three other binaries and the two other commands removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$h8')\" = x0ne-engine-cloud ] && [ \"\$(cat '$h8/x0ne-engine-cloud')\" = mine ] && [ \"\$(ls -A '$h/.local/bin')\" = x0ne ] && [ \"\$(cat '$h/.local/bin/x0ne')\" = mine ] && grep -qF 'Kept $h8/x0ne-engine-cloud: it is not the file its receipt lists' '$tmp/uninstall-beta8-other.log' && grep -qF 'Kept $h/.local/bin/x0ne: it is no link' '$tmp/uninstall-beta8-other.log' && ! grep -qF 'could not be removed' '$tmp/uninstall-beta8-other.log'"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/uninstall-beta8-other.log"
# A file of the user's in that directory: the four binaries and the commands go, the
# directory is kept for that file, which is said (it has no receipt in it to speak of).
by_hand8 uninstall-beta8-notes
echo notes >"$h8/notes.txt"
by_hand8_run uninstall-beta8-notes "$tmp/install-beta8.sh"
check uninstall-beta8-notes "exit $rc: the four binaries and the three commands removed; the directory kept for notes.txt, and said" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$h8')\" = notes.txt ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qxF 'Kept $h8: it is not empty.' '$tmp/uninstall-beta8-notes.log'"
# Files under those names that are not the release's (here, by the script as it ships, the
# files of these tests): each kept and named, and the three commands that lead to them
# with them: a command goes with its program, never without it. Nothing is removed.
by_hand8 uninstall-beta8-not-the-release
by_hand8_run uninstall-beta8-not-the-release "$installer"
check uninstall-beta8-not-the-release "exit $rc: four files that have not the SHA-256 of the release's binaries: each kept and named, and the three commands that lead to them; nothing removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(grep -c '^Kept $h8/.*: it is not the file its receipt lists' '$tmp/uninstall-beta8-not-the-release.log')\" = 4 ] && for b in $bins; do [ \"\$(cat '$h8/'\$b)\" = \"BETA8 \$b\" ] || exit 1; done && for l in $links; do [ \"\$(readlink '$h/.local/bin/'\$l)\" = ../lib/x0ne/bin/\$l ] && grep -qxF \"Kept $h/.local/bin/\$l: $h8/\$l, which it leads to, is kept.\" '$tmp/uninstall-beta8-not-the-release.log' || exit 1; done && ! grep -q '^Removed ' '$tmp/uninstall-beta8-not-the-release.log'"
# ~/.local/lib/x0ne/bin a link to a directory elsewhere, with programs under the four names
# and the three commands into it: a link is not followed. Kept, and named, the link and each
# command; what it leads to as it was.
by_hand8 uninstall-beta8-link
mkdir -m 0755 "$tmp/elsewhere8"
{ mv "$h8"/* "$tmp/elsewhere8/" && rmdir "$h8" && ln -s "$tmp/elsewhere8" "$h8"; } || true
by_hand8_run uninstall-beta8-link "$tmp/install-beta8.sh"
check uninstall-beta8-link "exit $rc: the link named bin kept and named, the three commands into it kept and named, the four files it leads to as they were" \
    sh -c "[ '$rc' = 0 ] && [ -L '$h8' ] && grep -qF 'Kept $h8: it is not a directory (a link is not followed)' '$tmp/uninstall-beta8-link.log' && [ \"\$(grep -c '^Kept $h/.local/bin/x0ne.*: no receipt of this script in $h8 lists it' '$tmp/uninstall-beta8-link.log')\" = 3 ] && ! grep -q '^Removed ' '$tmp/uninstall-beta8-link.log' && [ \"\$(ls -A '$tmp/elsewhere8' | wc -l | tr -d ' ')\" = 4 ] && [ -L '$h/.local/bin/x0ne' ]"
# Its directory is held as the others before anything of it is removed: not the user's (a
# fake ls shows uid 4242): refused, nothing removed.
by_hand8 uninstall-beta8-foreign
by_hand8_run uninstall-beta8-foreign "$tmp/install-beta8.sh" PATH="$tmp/uidls:$tmp/nogh" FAKE_LS_FOREIGN="$h8"
check uninstall-beta8-foreign "refused (exit $rc): the directory of that install is not yours (uid 4242); nothing removed" \
    sh -c "[ '$rc' = 1 ] && grep -qF '$h8 belongs to uid 4242' '$tmp/uninstall-beta8-foreign.log' && grep -qF 'Nothing was removed.' '$tmp/uninstall-beta8-foreign.log' && ! grep -q '^Removed ' '$tmp/uninstall-beta8-foreign.log' && [ -L '$h/.local/bin/x0ne' ] && [ \"\$(ls -A '$h8' | wc -l | tr -d ' ')\" = 4 ]"
# With the archive of the release itself (ENGINE_ARCHIVE, when its four binaries have the
# four SHA-256 above): the script as it ships removes the release's own binaries.
if [ "$real" = 1 ]; then
    mkdir "$tmp/real8"
    tar -xzf "$ENGINE_ARCHIVE" -C "$tmp/real8"
    real8=$(for b in $bins; do printf '%s  %s\n' "$(sha "$tmp/real8/x0ne-engine-$target/$b")" "$b"; done)
    if [ "$real8" = "$beta8_sums" ]; then
        by_hand8 uninstall-beta8-release
        for b in $bins; do cat "$tmp/real8/x0ne-engine-$target/$b" >"$h8/$b"; done
        by_hand8_run uninstall-beta8-release "$installer"
        check uninstall-beta8-release "exit $rc: the binaries of the signed release v0.2.0-beta.8, laid out as it installed them, removed by the script as it ships, with the commands and the directories" \
            sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qxF 'Removed $h8' '$tmp/uninstall-beta8-release.log'"
    else
        echo "skip  uninstall-beta8-release: ENGINE_ARCHIVE does not hold the four binaries of v0.2.0-beta.8"
    fi
fi
# X0NE_ENGINE_VERSION is an install's: --uninstall does not read it. Left exported by the
# shell that installed a version, set to nothing or to a word that names no version, it
# changes nothing: all of it is removed.
uv=0
for a in 0.2.0-beta.8 "" latest; do
    uv=$((uv + 1))
    by_hand "uninstall-env-$uv"
    by_hand_run "uninstall-env-$uv" X0NE_ENGINE_VERSION="$a"
    check "uninstall-env (X0NE_ENGINE_VERSION='$a')" "exit $rc: the variable is not read: the commands, the release and ~/.local/lib/x0ne removed" \
        sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qxF 'Removed $hr' '$tmp/uninstall-env-$uv.log'"
done
# Every command --uninstall keeps is named, with the reason: one that is a file, one that
# is a directory, a link with another text (here to the release's file by its whole path).
# The release itself, which its receipt lists, is removed.
by_hand uninstall-command-kept
{ rm -f "$h/.local/bin/x0ne" "$h/.local/bin/x0ne-engine" "$h/.local/bin/x0ne-engine-proxy" && echo mine >"$h/.local/bin/x0ne" && ln -s "$hr/x0ne-engine" "$h/.local/bin/x0ne-engine" && mkdir "$h/.local/bin/x0ne-engine-proxy"; } || true
by_hand_run uninstall-command-kept
check uninstall-command-kept "exit $rc: the three commands kept, each named with its reason (a file, a link with another text, a directory); the release removed" \
    sh -c "[ '$rc' = 0 ] && grep -qxF 'Kept $h/.local/bin/x0ne: it is no link, and the commands of this script are links.' '$tmp/uninstall-command-kept.log' && grep -qxF 'Kept $h/.local/bin/x0ne-engine: its link is not one this script makes (../lib/x0ne/<version>/x0ne-engine).' '$tmp/uninstall-command-kept.log' && grep -qxF 'Kept $h/.local/bin/x0ne-engine-proxy: it is no link, and the commands of this script are links.' '$tmp/uninstall-command-kept.log' && [ \"\$(cat '$h/.local/bin/x0ne')\" = mine ] && [ -L '$h/.local/bin/x0ne-engine' ] && [ -d '$h/.local/bin/x0ne-engine-proxy' ] && [ ! -e '$hr' ] && [ \"\$(grep -c '^Kept $h/.local/bin/' '$tmp/uninstall-command-kept.log')\" = 3 ]"
# A command goes with its program, never without it: where a program of a release is kept
# (changed since: another SHA-256), the command that leads to it is kept too, and named; the
# two other commands and the seven other files go. A command whose program is not there any
# more (removed by hand) leads nowhere, and goes with the rest.
by_hand uninstall-program-kept
echo changed >"$hr/x0ne-engine"
by_hand_run uninstall-program-kept
check uninstall-program-kept "exit $rc: x0ne-engine, changed, kept and named, and the command that leads to it kept and named; the two other commands and the seven other files removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(cat '$hr/x0ne-engine')\" = changed ] && [ \"\$(readlink '$h/.local/bin/x0ne-engine')\" = ../lib/x0ne/v1.2.3/x0ne-engine ] && [ \"\$(ls -A '$h/.local/bin')\" = x0ne-engine ] && [ \"\$(ls -A '$hr' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt x0ne-engine ' ] && grep -qxF 'Kept $h/.local/bin/x0ne-engine: $hr/x0ne-engine, which it leads to, is kept.' '$tmp/uninstall-program-kept.log' && grep -qF 'Kept $hr/x0ne-engine: it is not the file its receipt lists' '$tmp/uninstall-program-kept.log'"
by_hand uninstall-program-gone
rm -f "$hr/x0ne-engine-proxy"
by_hand_run uninstall-program-gone
check uninstall-program-gone "exit $rc: a command whose program is not there any more is removed with the rest: nothing left" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qxF 'Removed $h/.local/bin/x0ne-engine-proxy' '$tmp/uninstall-program-gone.log'"
# The same holds once the removal has begun: a command is removed only after the program it
# leads to is gone. A program that rm leaves (a fake rm, as in a directory that does not let
# go of what it holds) keeps its command, which is named; the other programs go, and their
# commands after them; the program is named at the end, exit 1. Then, rm working again, the
# receipt that was kept removes the rest.
# paired <~/.local/bin> <release's directory>: true when each of the three programs that is
# still in that directory has its command, the link an install made: never a program left
# without its command.
# shellcheck disable=SC2317 # called through check
paired() {
    for pl in $links; do
        if [ -e "$2/$pl" ] || [ -L "$2/$pl" ]; then
            [ "$(readlink "$1/$pl" 2>/dev/null)" = "../lib/x0ne/${2##*/}/$pl" ] || return 1
        fi
    done
}
by_hand uninstall-program-stays
by_hand_run uninstall-program-stays PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL="*/v1.2.3/x0ne-engine"
check uninstall-program-stays "failed (exit $rc): x0ne-engine, which rm left, named at the end, once; the command that leads to it kept and named; the two other commands and the seven other files removed, the receipt kept; no lock left" \
    sh -c "[ '$rc' = 1 ] && grep -qxF 'error: these could not be removed:' '$tmp/uninstall-program-stays.log' && [ \"\$(grep -c '^  $h' '$tmp/uninstall-program-stays.log')\" = 1 ] && grep -qxF '  $hr/x0ne-engine' '$tmp/uninstall-program-stays.log' && grep -qxF 'Kept $h/.local/bin/x0ne-engine: $hr/x0ne-engine, which it leads to, could not be removed.' '$tmp/uninstall-program-stays.log' && [ \"\$(ls -A '$h/.local/bin')\" = x0ne-engine ] && [ \"\$(ls -A '$hr' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt x0ne-engine ' ] && [ \"\$(grep -c '^Removed $h/.local/bin/' '$tmp/uninstall-program-stays.log')\" = 2 ] && [ ! -e '$h/.local/$lockname' ]"
check uninstall-program-stays "no program is left without its command" paired "$h/.local/bin" "$hr"
[ "$rc" = 1 ] || sed 's/^/      /' "$tmp/uninstall-program-stays.log"
by_hand_run uninstall-program-stays
check uninstall-program-stays "then, rm working again: exit $rc, the program, its command after it, the receipt and the directories removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qxF 'Removed $h/.local/bin/x0ne-engine' '$tmp/uninstall-program-stays.log' && grep -qxF 'Removed $hr' '$tmp/uninstall-program-stays.log'"
# A command that rm leaves, its program gone before it: named at the end, exit 1; the two
# other commands go; nothing stops there. The release's directory keeps its receipt, by
# which the next run removes that command.
by_hand uninstall-command-stays
by_hand_run uninstall-command-stays PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL="*/.local/bin/x0ne-engine"
check uninstall-command-stays "failed (exit $rc): the command x0ne-engine, which rm left, named at the end, once; the eight files and the two other commands removed; the receipt kept in its directory; no lock left" \
    sh -c "[ '$rc' = 1 ] && grep -qxF 'error: these could not be removed:' '$tmp/uninstall-command-stays.log' && [ \"\$(grep -c '^  $h' '$tmp/uninstall-command-stays.log')\" = 1 ] && grep -qxF '  $h/.local/bin/x0ne-engine' '$tmp/uninstall-command-stays.log' && [ \"\$(ls -A '$h/.local/bin')\" = x0ne-engine ] && [ -L '$h/.local/bin/x0ne-engine' ] && [ \"\$(ls -A '$hr')\" = '$receipt' ] && ! grep -qF 'stopped there' '$tmp/uninstall-command-stays.log' && ! grep -q '^Removed $hr' '$tmp/uninstall-command-stays.log' && [ ! -e '$h/.local/$lockname' ]"
check uninstall-command-stays "no program is left without its command" paired "$h/.local/bin" "$hr"
[ "$rc" = 1 ] || sed 's/^/      /' "$tmp/uninstall-command-stays.log"
by_hand_run uninstall-command-stays
check uninstall-command-stays "then, rm working again: exit $rc, that command, the receipt and the directories removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qxF 'Removed $h/.local/bin/x0ne-engine' '$tmp/uninstall-command-stays.log' && grep -qxF 'Removed $hr' '$tmp/uninstall-command-stays.log'"
# The same for an install made by 0.2.0-beta.8: a binary of its directory that rm leaves
# keeps its command; that directory, which has no receipt in it, stays with it.
by_hand8 uninstall-beta8-program-stays
by_hand8_run uninstall-beta8-program-stays "$tmp/install-beta8.sh" PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL="*/x0ne/bin/x0ne-engine-proxy"
check uninstall-beta8-program-stays "failed (exit $rc): x0ne-engine-proxy, which rm left, named at the end; the command that leads to it kept and named; the three other binaries and the two other commands removed" \
    sh -c "[ '$rc' = 1 ] && grep -qxF '  $h8/x0ne-engine-proxy' '$tmp/uninstall-beta8-program-stays.log' && grep -qxF 'Kept $h/.local/bin/x0ne-engine-proxy: $h8/x0ne-engine-proxy, which it leads to, could not be removed.' '$tmp/uninstall-beta8-program-stays.log' && [ \"\$(ls -A '$h/.local/bin')\" = x0ne-engine-proxy ] && [ \"\$(readlink '$h/.local/bin/x0ne-engine-proxy')\" = ../lib/x0ne/bin/x0ne-engine-proxy ] && [ \"\$(ls -A '$h8')\" = x0ne-engine-proxy ] && [ ! -e '$h/.local/$lockname' ]"
check uninstall-beta8-program-stays "no program is left without its command" paired "$h/.local/bin" "$h8"
[ "$rc" = 1 ] || sed 's/^/      /' "$tmp/uninstall-beta8-program-stays.log"

if [ ! -e /lib64/ld-linux-x86-64.so.2 ]; then
    # No glibc loader (musl): the installer must stop before it downloads anything.
    : >"$tmp/requests"
    try no-glibc refused "no glibc loader at /lib64/ld-linux-x86-64.so.2" "$url/good"
    check no-glibc "no request reached the server" test ! -s "$tmp/requests"
    echo "installer: $n ok (no glibc loader on this system: of install.sh, the refusal only)"
    exit "$fail"
fi
me=$(id -u)
# sticky_of <physical path>: the last directory on it that is root's, sticky and writable by
# its group or others (/tmp, as a rule), or nothing: under such a directory the installer
# suggests no line for a shell startup file. (Run in $(...): IFS is changed there alone.)
sticky_of() {
    s_last='' s_d=''
    IFS=/
    for s_c in ${1#/}; do
        s_d=$s_d/$s_c
        # shellcheck disable=SC2012 # one known path, no name parsing
        case $(ls -ldn "$s_d" | awk '{ print $3 ":" $1 }') in 0:d????w???[tT]* | 0:d???????w[tT]*) s_last=$s_d ;; esac
    done
    printf '%s\n' "$s_last"
}
sticky_above=$(sticky_of "$tmp")

# ── The install ──────────────────────────────────────────────────────────────
: >"$tmp/requests"
try default installed "Linked $tmp/home-default/.local/bin/x0ne-engine-proxy -> ../lib/x0ne/v$version/x0ne-engine-proxy" "$url/good"
# The four downloads, the signed list first, then the two archives, and no other request
# (no telemetry).
want_req=$(printf 'https /good/download/v%s/%s\n' "$version" SHA256SUMS "$version" SHA256SUMS.sig "$version" "$asset" "$version" "$passet")
check default "only SHA256SUMS, SHA256SUMS.sig, then the archive of v$version and that of its x0ne-proxy were requested: four requests" test "$(cat "$tmp/requests")" = "$want_req"
# same_files <dir> [<release>]: <dir> holds what the archive of that release (the good one)
# holds in its top directory, byte for byte; x0ne-proxy and, under proxy/, the rest of what
# its archive holds (proxy_same); the receipt of both; and nothing else.
# shellcheck disable=SC2317 # called through check
same_files() {
    sf_rel=${2:-$goodrel}
    rm -rf "$tmp/x"
    mkdir "$tmp/x"
    tar -xzf "$sf_rel/$asset" -C "$tmp/x"
    for f in $bins $docs; do [ "$(sha "$tmp/x/x0ne-engine-$target/$f")" = "$(sha "$1/$f")" ] || return 1; done
    [ "$(cat "$1/$receipt")" = "$(receipt_of "$tmp/x/x0ne-engine-$target" "${1##*/}" "$sf_rel/$passet")" ] && [ "$(mode "$1/$receipt")" = -rw------- ] || return 1
    proxy_same "$1" "$sf_rel/$passet" || return 1
    # shellcheck disable=SC2012 # names this script made
    [ "$(ls -A "$1" | LC_ALL=C sort | tr '\n' ' ')" = "$({ ls -A "$tmp/x/x0ne-engine-$target" && printf '%s\n' "$receipt" "$pbin" proxy; } | LC_ALL=C sort | tr '\n' ' ')" ]
}
check default "the versioned directory v$version holds the archive's eight files, byte for byte, x0ne-proxy and under proxy/ the rest of its archive, their receipt (the SHA-256 and name of each, the three links' texts; 0600), and nothing else" same_files "$ldir/v$version"
# The layout of x0ne-proxy, on its own: its binary beside x0ne, where x0ne looks for it, the
# files packed with it and its pins under proxy/, at the paths of the archive; the modes set
# by the installer; and the lines of the receipt, before those of the links.
check proxy-layout "x0ne-proxy beside x0ne (0755); under proxy/ every other file of its archive at its path, byte for byte (0644), the directories 0755; nothing else there; each file of one name" \
    proxy_same "$ldir/v$version" "$goodrel/$passet"
check proxy-layout "the pins where x0ne looks for them: $(cd "$ldir/v$version" 2>/dev/null && find proxy/pins -name pins.toml 2>/dev/null | LC_ALL=C sort | tr '\n' ' ')" \
    sh -c "[ -n \"\$(find '$ldir/v$version/proxy/pins' -mindepth 2 -maxdepth 2 -name pins.toml -type f 2>/dev/null)\" ]"
# proxy-pins.py, which x0ne-proxy's README says is beside it in the archive: beside that
# README in the install too, the archive's bytes, a file that is read (0644), not a command.
# shellcheck disable=SC2317 # called through check
tool_there() {
    [ "$(mode "$ldir/v$version/proxy/proxy-pins.py")" = -rw-r--r-- ] && [ "$(mode "$ldir/v$version/proxy/README.md")" = -rw-r--r-- ] || return 1
    rm -rf "$tmp/xp"
    mkdir "$tmp/xp"
    tar -xzf "$goodrel/$passet" -C "$tmp/xp" "$ptop/proxy-pins.py" && cmp -s "$tmp/xp/$ptop/proxy-pins.py" "$ldir/v$version/proxy/proxy-pins.py"
}
check proxy-layout "proxy-pins.py, which writes the pins of another image, beside x0ne-proxy's README under proxy/ (0644), the archive's byte for byte" tool_there
# shellcheck disable=SC2317 # called through check
proxy_receipt() {
    preceipt_of "$goodrel/$passet" >"$tmp/proxy.lines"
    grep -qx '[0-9a-f]\{64\}  x0ne-proxy' "$tmp/proxy.lines" || return 1
    # Each of those lines is a line of the receipt, whole, and they stand before the links.
    while IFS= read -r pr_line; do grep -qxF -e "$pr_line" "$1" || return 1; done <"$tmp/proxy.lines"
    [ "$(tail -n 3 "$1")" = "$(for l in $links; do printf '../lib/x0ne/%s/%s\n' "$2" "$l"; done)" ] &&
        [ "$(grep -c . "$1")" = "$((8 + $(grep -c . "$tmp/proxy.lines") + 3))" ]
}
check proxy-receipt "the receipt lists x0ne-proxy and proxy/<path> for each other file of its archive, each with its SHA-256, after the eight files and before the three links, and no other line" \
    proxy_receipt "$ldir/v$version/$receipt" "v$version"
# shellcheck disable=SC2317 # called through check
default_layout() {
    for b in $bins $pbin; do [ "$(mode "$ldir/v$version/$b")" = -rwxr-xr-x ] || return 1; done
    for f in $docs; do [ "$(mode "$ldir/v$version/$f")" = -rw-r--r-- ] || return 1; done
    [ "$(mode "$ldir/v$version/proxy")" = drwxr-xr-x ] || return 1
    for d in "$home/.local" "$home/.local/lib" "$ldir" "$dir"; do [ "$(mode "$d")" = drwxr-xr-x ] || return 1; done
    # shellcheck disable=SC2012 # names this script expects
    [ "$(ls -A "$ldir")" = "v$version" ] && [ "$(ls -A "$dir" | sort | tr '\n' ' ')" = "x0ne x0ne-engine x0ne-engine-proxy " ] &&
        [ "$(ls -A "$home/.local" | sort | tr '\n' ' ')" = "bin lib " ]
}
check default "binaries 0755, x0ne-proxy among them, license files 0644, the four directories it made and proxy 0755; v$version alone in ~/.local/lib/x0ne, the three commands alone in ~/.local/bin (none for x0ne-proxy), lib and bin alone in ~/.local" default_layout
if [ "$real" = 1 ]; then
    for b in $bins; do check default "$b is an ELF program" elf "$ldir/v$version/$b"; done
    check default "x0ne --version through its link: $("$dir/x0ne" --version 2>&1 | head -n 2 | tr '\n' ' ')" "$dir/x0ne" --version
fi
if [ "$preal" = 1 ]; then
    check default "$pbin is an ELF program" elf "$ldir/v$version/$pbin"
    check default "x0ne --version names the x0ne-proxy beside it, at this version: $("$dir/x0ne" --version 2>&1 | grep '^x0ne-proxy' | tr '\n' ' ')" \
        sh -c "'$dir/x0ne' --version 2>&1 | grep -qxF 'x0ne-proxy $version'"
    # The tool of the real archive runs from the install, with nothing else of the repository.
    tool_says=$(cd "$ldir/v$version/proxy" 2>/dev/null && python3 -I proxy-pins.py 2>&1 </dev/null) || true
    # shellcheck disable=SC2016 # the text that sh runs
    check default "proxy-pins.py runs from the install: $(printf '%s' "$tool_says" | head -n 1 | cut -c1-100)" \
        sh -c 'case $1 in "usage: proxy-pins.py "*) ;; *) exit 1 ;; esac' sh "$tool_says"
    psize=$(wc -c <"$goodrel/$passet" | tr -d ' ')
    check default "x0ne-proxy's archive, $psize bytes and $(tar -tzf "$goodrel/$passet" | grep -c .) entries, is under the cap of $cap_archive bytes" test "$psize" -le "$cap_archive"
fi
if [ -n "$sticky_above" ]; then
    check default "no line for a shell startup file suggested: $sticky_above, above HOME, is root's and sticky" \
        sh -c "! grep -qF 'export PATH=' '$tmp/default.log' && grep -qF 'No line for a shell startup file is suggested: $sticky_above, above HOME' '$tmp/default.log'"
else
    check default "the PATH hint names ~/.local/bin: export PATH=\"$dir:\$PATH\"" grep -qF "export PATH=\"$dir:\$PATH\"" "$tmp/default.log"
fi
# The line for a startup file, under directories no other account can take over (a directory
# mktemp makes in HOME, not under /tmp), for a path a PATH entry and a shell line read as it
# is; none for a path with a colon. Where the HOME of whoever runs these tests is itself
# under a directory that is root's and sticky (a private HOME a CI made under /tmp), the
# install there omits the line, rightly: that is what is checked then, and the line itself is
# skipped (never under X0NE_REQUIRE_CI_TOOLS: the matrix must test the line).
if [ -n "${HOME:-}" ] && [ -d "$HOME" ] && hint_home=$(mktemp -d "$HOME/.x0ne-installer-hint.XXXXXX"); then
    hint_home=$(cd "$hint_home" && pwd -P)
    mkdir -m 0755 "$hint_home/plain" "$hint_home/a:b"
    hint_sticky=$(sticky_of "$hint_home")
    run hint "$url/good" HOME="$hint_home/plain"
    if [ "$rc" != 0 ] && [ -z "${X0NE_REQUIRE_CI_TOOLS:-}" ] && grep -qE 'writable by|belongs to|cannot be (read|searched)|is a link' "$tmp/hint.log"; then
        echo "skip  hint, hint-colon: the path of HOME ($HOME) does not pass the installer's rule here"
    elif [ -n "$hint_sticky" ] && [ -z "${X0NE_REQUIRE_CI_TOOLS:-}" ]; then
        check hint "installed (exit $rc), no line for a shell startup file: $hint_sticky, above this HOME, is root's and sticky" \
            sh -c "[ '$rc' = 0 ] && ! grep -qF 'export PATH=' '$tmp/hint.log' && grep -qF 'No line for a shell startup file is suggested: $hint_sticky, above HOME' '$tmp/hint.log'"
        [ "$rc" = 0 ] || sed 's/^/      /' "$tmp/hint.log"
        echo "skip  the line of hint, hint-colon: HOME ($HOME) is under $hint_sticky, root's and sticky"
    else
        check hint "installed (exit $rc), with the line: export PATH=\"$hint_home/plain/.local/bin:\$PATH\"" \
            sh -c "[ '$rc' = 0 ] && grep -qxF '  export PATH=\"$hint_home/plain/.local/bin:\$PATH\"' '$tmp/hint.log'"
        [ "$rc" = 0 ] || sed 's/^/      /' "$tmp/hint.log"
        run hint-colon "$url/good" HOME="$hint_home/a:b"
        check hint-colon "installed (exit $rc), no line: the path holds a colon" \
            sh -c "[ '$rc' = 0 ] && ! grep -qF 'export PATH=' '$tmp/hint-colon.log' && grep -qF 'No line for a shell startup file is suggested: $hint_home/a:b/.local/bin holds a character' '$tmp/hint-colon.log'"
    fi
elif [ -n "${X0NE_REQUIRE_CI_TOOLS:-}" ]; then
    ko "hint: no directory could be made in HOME (${HOME:-unset})"
else
    echo "skip  hint, hint-colon: no directory could be made in HOME (${HOME:-unset})"
fi
check default "the signature verified: Good \"x0ne-engine-release\" signature for dev@x0ne.co" \
    grep -qF 'Signature verified: Good "x0ne-engine-release" signature for dev@x0ne.co' "$tmp/default.log"
# No variable but HOME says where the installer writes: the two that named its directories
# before 0.2.0-beta.9, TMPDIR, and the names of install.sh's own variables, all set to a
# trap directory, change nothing.
trap_dir="$tmp/env-trap"
mkdir -m 0700 "$trap_dir"
try env-ignored installed "Installed $tmp/home-env-ignored/.local/lib/x0ne/v$version" "$url/good" \
    X0NE_ENGINE_INSTALL_DIR="$trap_dir" X0NE_ENGINE_BINARIES_DIR="$trap_dir" TMPDIR="$trap_dir" \
    H="$trap_dir" LIB="$trap_dir" BIN="$trap_dir" WORK="$trap_dir" LINK_NEW="$trap_dir/x" TAG=vTRAP ME=4242 \
    LIB_OK=1 BIN_OK=1 STICKY="$trap_dir" TOP=trap ASSET=trap \
    PTOP=trap PASSET=trap PBIN=trap PDOCS=trap PPINS="$trap_dir/x" PDIRS="$trap_dir" MAX_PROXY_ENTRIES=0
check env-ignored "nothing made in the trap directory" test -z "$(ls -A "$trap_dir")"
# path-hostile: the copy of install.sh that sets PATH itself, run with a PATH whose every
# program is a fake that leaves a trace and fails, behind a relative directory of such fakes:
# installed, and none ran.
mkdir "$tmp/hostile" "$tmp/hostile-cwd" "$tmp/hostile-cwd/tools"
mkdir -m 0755 "$tmp/home-path-hostile"
for p in awk cat chmod cp curl cut env getent getfacl gh grep gzip head id ln ls mkdir mv pwd readlink realpath rm rmdir sha256sum shasum ssh-keygen stat tar timeout tr uname wc; do
    # The trace is made by the shell itself: a touch would be looked up in that PATH too.
    printf '#!/bin/sh\n# TEST fake %s of a PATH given.\n: >>"%s"\nexit 1\n' "$p" "$tmp/canary-path" >"$tmp/hostile/$p"
    cp "$tmp/hostile/$p" "$tmp/hostile-cwd/tools/$p"
done
chmod 0755 "$tmp/hostile"/* "$tmp/hostile-cwd/tools"/*
rc=0
(cd "$tmp/hostile-cwd" && env PATH="tools:$tmp/hostile" HOME="$tmp/home-path-hostile" X0NE_ENGINE_RELEASES_URL="$url/good" \
    CURL_CA_BUNDLE="$tmp/cert.pem" /bin/sh "$shipped") >"$tmp/path-hostile.log" 2>&1 || rc=$?
check path-hostile "installed (exit $rc) with a PATH whose every program is a fake that leaves a trace: none ran" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$tmp/canary-path' ] && [ -L '$tmp/home-path-hostile/.local/bin/x0ne' ] && [ -f '$tmp/home-path-hostile/.local/lib/x0ne/v$version/x0ne-engine' ]"
if [ "$rc" != 0 ] || [ -e "$tmp/canary-path" ]; then sed 's/^/      /' "$tmp/path-hostile.log"; fi

TAG_WANT=v0.0.1-test
ARGS="--version 0.0.1-test"
try version-option installed "Installed $tmp/home-version-option/.local/lib/x0ne/v0.0.1-test" "$url/good"
ARGS="--version=v0.0.1-test"
try version-equals installed "Installed $tmp/home-version-equals/.local/lib/x0ne/v0.0.1-test" "$url/good"
ARGS=
try version-env installed "Installed $tmp/home-version-env/.local/lib/x0ne/v0.0.1-test" "$url/good" X0NE_ENGINE_VERSION=0.0.1-test
TAG_WANT=
ARGS="--version 9.9.9"
try version-unpublished refused "no SHA256SUMS for v9.9.9: this release is not published" "$url/good"
ARGS="--version ../../x"
try version-invalid refused "invalid version: '../../x'" "$url/good"
# A version is the name of a release: v, three numbers of digits alone with a dot between,
# then nothing, or - or + and what follows. No other name is asked for, nor made a directory
# of ~/.local/lib/x0ne (--uninstall takes no other): a second or third part that only starts
# with a digit, a part missing or empty, a fourth number. An empty value is no version
# either, from the option or from the variable: the release the script names is not
# installed in its place.
: >"$tmp/requests"
for bad in latest 1.2 v1 1.2.x 1.2.3_4 1.2-rc.3 v1.2-rc.3 1.2alpha.3 1..2.3 1..3 1.2.3.4 1.2.3beta 1.x.3 .2.3 1.2.-3 1.2.3- 1.2.3-rc. vv1.2.3; do
    ARGS="--version $bad"
    try "version-not-a-release-$bad" refused "invalid version: '$bad'" "$url/good"
done
ARGS="--version="
try version-equals-empty refused "invalid version: ''" "$url/good"
ARGS=
try version-env-empty refused "invalid version: ''" "$url/good" X0NE_ENGINE_VERSION=
mkdir -m 0755 "$tmp/home-version-option-empty"
rc=0
env PATH="$tmp/nogh" HOME="$tmp/home-version-option-empty" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
    sh "$installer" --version '' >"$tmp/version-option-empty.log" 2>&1 || rc=$?
check version-option-empty "refused (exit $rc): invalid version: ''" \
    sh -c "[ '$rc' != 0 ] && grep -qF \"invalid version: ''\" '$tmp/version-option-empty.log' && [ -z \"\$(ls -A '$tmp/home-version-option-empty')\" ]"
# What follows the three numbers is of letters, digits, dots, + and - alone: no / that would
# lead the URL and the directory elsewhere, no other character.
ARGS="--version 1.2.3-a/../../b"
try version-suffix-slash refused "invalid version: '1.2.3-a/../../b'" "$url/good"
ARGS="--version 1.2.3-a_b"
try version-suffix-underscore refused "invalid version: '1.2.3-a_b'" "$url/good"
check version-not-a-release "no request reached the server" test ! -s "$tmp/requests"
# What follows the three numbers, after - or +, is taken as it is: asked for by that name.
ARGS="--version 9.9.9+b.1-x"
try version-build-suffix refused "no SHA256SUMS for v9.9.9+b.1-x: this release is not published" "$url/good"
ARGS="--version"
try version-no-value refused "--version needs a value" "$url/good"
ARGS="--bogus"
try unknown-option refused "sh install.sh --uninstall" "$url/good"
ARGS=

# install.sh expands no pattern, so an option of bash about patterns that its caller exported
# (BASHOPTS: failglob makes a pattern that matches nothing an error, nullglob makes it nothing)
# changes nothing: installed in a HOME that is new, where ~/.local/lib/x0ne holds nothing yet,
# then removed, by a bash that starts with each.
if command -v bash >/dev/null 2>&1; then
    for o in failglob nullglob; do
        SH=bash
        try "$o" installed "Linked $tmp/home-$o/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good" BASHOPTS="$o"
        SH='sh'
        rc=0
        env PATH="$tmp/nogh" HOME="$home" BASHOPTS="$o" bash "$installer" --uninstall >"$tmp/$o.uninstall.log" 2>&1 || rc=$?
        check "$o" "--uninstall under bash with $o: exit $rc, the commands and ~/.local/lib/x0ne removed" \
            sh -c "[ '$rc' = 0 ] && [ ! -e '$ldir' ] && [ ! -L '$dir/x0ne' ]"
    done
elif [ -n "${X0NE_REQUIRE_CI_TOOLS:-}" ]; then
    ko "failglob, nullglob: no bash here"
else
    echo "skip  failglob, nullglob: no bash here"
fi
# An upgrade: v0.0.1-test, then v$version, in one HOME. The links switch to the new version;
# the older stays in its directory, as it was, until --uninstall.
ARGS="--version 0.0.1-test"
run upgrade "$url/good"
ARGS=
try upgrade installed "Linked $tmp/home-upgrade/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
check upgrade "v0.0.1-test kept as it was" grep -q OLDER "$ldir/v0.0.1-test/x0ne-engine"
check upgrade "v0.0.1-test whole still: its eight files, its x0ne-proxy and proxy/, its receipt, as its two archives have them, and nothing else" \
    same_files "$ldir/v0.0.1-test" "$older"
check upgrade "v$version whole beside it, with its own x0ne-proxy" same_files "$ldir/v$version"
# The same version again, from another archive of it: its eight files replaced, each by a
# rename onto its name; a file and a directory put there since are not the installer's, and
# stay (nothing is removed but by its name); the links the same.
run reinstall "$url/good"
# (A preparation that fails, on an installer that put nothing there, leaves the check to fail.)
{ echo yours >"$ldir/v$version/planted" && mkdir "$ldir/v$version/sub" && echo yours >"$ldir/v$version/sub/x0ne"; } 2>/dev/null || true
try reinstall installed "Installed $tmp/home-reinstall/.local/lib/x0ne/v$version" "$url/good2"
# shellcheck disable=SC2317 # called through check
reinstalled() {
    for f in $bins $docs; do grep -q GOOD2 "$ldir/v$version/$f" || return 1; done
    [ "$(cat "$ldir/v$version/planted")" = yours ] && [ "$(cat "$ldir/v$version/sub/x0ne")" = yours ]
}
check reinstall "the eight files are the second archive's; the file and the directory put there since kept" reinstalled
check reinstall "x0ne-proxy and the files packed with it are the second archive's too" \
    sh -c "grep -q GOOD2 '$ldir/v$version/$pbin' && grep -q GOOD2 '$ldir/v$version/proxy/README.md' && grep -q GOOD2 '$ldir/v$version/proxy/pins/x0ne-cvm-0.0.1/pins.toml'"
# The same between two archives made here, whose pins have the same names: every file of the
# release's directory is the second's, x0ne-proxy and all under proxy/ too, byte for byte,
# each of one name, and the receipt is the second's: nothing of the first is left.
run reinstall-proxy "$url/good2"
try reinstall-proxy installed "Installed $tmp/home-reinstall-proxy/.local/lib/x0ne/v$version" "$url/pcrafted-modes"
check reinstall-proxy "the same version again, from another archive of each: the eight files, x0ne-proxy, all under proxy/ and the receipt are the second's, and nothing else is there" \
    same_files "$ldir/v$version" "$tmp/www/pcrafted-modes/download/v$version"
# The layout of 0.2.0-beta.8: the binaries in ~/.local/lib/x0ne/bin, the commands links to
# them. The links now lead to v$version; that directory stays as it was, and is named.
h="$tmp/home-migrate-beta8"
(umask 022 && mkdir -p "$h/.local/lib/x0ne/bin" "$h/.local/bin")
for b in $bins; do printf '#!/bin/sh\necho "%s BETA8"\n' "$b" >"$h/.local/lib/x0ne/bin/$b"; done
chmod 0755 "$h/.local/lib/x0ne/bin"/*
for l in $links; do ln -s "../lib/x0ne/bin/$l" "$h/.local/bin/$l"; done
try migrate-beta8 installed "$h/.local/lib/x0ne/bin holds an install made before 0.2.0-beta.9, kept" "$url/good"
check migrate-beta8 "the four binaries of that install kept as they were" \
    sh -c "for b in $bins; do grep -q BETA8 '$h/.local/lib/x0ne/bin/'\$b || exit 1; done"
# The whole way from 0.2.0-beta.8: its install, then an install by this script (the copy that
# takes the files of these tests for that release's binaries), then --uninstall: the new
# release goes by its receipt, the old binaries by what stands for theirs, and nothing of
# either is left.
by_hand8 migrate-beta8-uninstall
installer_was=$installer
installer=$tmp/install-beta8.sh
try migrate-beta8-uninstall installed "$h8 holds an install made before 0.2.0-beta.9, kept: --uninstall removes it" "$url/good"
installer=$installer_was
by_hand8_run migrate-beta8-uninstall "$tmp/install-beta8.sh"
check migrate-beta8-uninstall "then --uninstall: exit $rc, the new release, the four binaries of 0.2.0-beta.8 and their directory, the commands and ~/.local/lib/x0ne removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$h/.local/bin')\" ] && grep -qxF 'Removed $h8' '$tmp/migrate-beta8-uninstall.log' && grep -qxF 'Removed $h/.local/lib/x0ne/v$version' '$tmp/migrate-beta8-uninstall.log' && ! grep -q '^Kept /' '$tmp/migrate-beta8-uninstall.log'"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/migrate-beta8-uninstall.log"
# ~/.local/lib/x0ne/bin a link to a directory of programs of another's: not named as an
# install of this script's (its removal by hand would remove that directory's files), kept.
h="$tmp/home-migrate-beta8-link"
(umask 022 && mkdir -p "$h/.local/lib/x0ne" "$h/.local/bin" "$tmp/foreign-bin")
for b in $bins; do echo FOREIGN >"$tmp/foreign-bin/$b"; done
ln -s "$tmp/foreign-bin" "$h/.local/lib/x0ne/bin"
try migrate-beta8-link installed "Linked $h/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
check migrate-beta8-link "not named as an install made before 0.2.0-beta.9; what it leads to kept" \
    sh -c "! grep -qF 'holds an install made before' '$tmp/migrate-beta8-link.log' && for b in $bins; do grep -q FOREIGN '$tmp/foreign-bin/'\$b || exit 1; done"
# A link in ~/.local/lib/x0ne that leads to ~/.local/bin (or anywhere: an automount, say) is
# not the installer's and is not followed, by the check that ~/.local/bin is no directory of
# ~/.local/lib/x0ne either: installed, the link kept.
h="$tmp/home-lib-link-to-bin"
(umask 022 && mkdir -p "$h/.local/lib/x0ne" "$h/.local/bin")
ln -s ../../bin "$h/.local/lib/x0ne/bin"
try lib-link-to-bin installed "Linked $h/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
check lib-link-to-bin "the link kept as it was" test "$(readlink "$h/.local/lib/x0ne/bin")" = ../../bin
# ~/.local/bin and a directory of ~/.local/lib/x0ne one directory, by a mount (here the
# binaries' directory of 0.2.0-beta.8 mounted on ~/.local/bin): the commands would be written
# among what that directory holds. Refused before any request, by --uninstall too. Only root
# mounts, and only where unshare gives a namespace to mount in: skipped otherwise.
# in_mount_ns <script> [arg ...]: that sh script in a new mount namespace, as root there.
in_mount_ns() {
    unshare -rm sh -euc "$@"
}
can_mount=0
mkdir "$tmp/mnt-a" "$tmp/mnt-b"
# shellcheck disable=SC2016 # the text that sh runs
if [ "$(id -u)" = 0 ] && command -v unshare >/dev/null 2>&1 &&
    in_mount_ns 'mount --bind "$1" "$2" && [ "$1" -ef "$2" ]' sh "$tmp/mnt-a" "$tmp/mnt-b" 2>/dev/null; then
    can_mount=1
    h="$tmp/home-bin-mount"
    (umask 022 && mkdir -p "$h/.local/lib/x0ne/bin" "$h/.local/bin")
    for b in $bins; do echo BETA8 >"$h/.local/lib/x0ne/bin/$b"; done
    : >"$tmp/requests"
    for a in "" --uninstall; do
        rc=0
        # shellcheck disable=SC2016,SC2086 # the text that sh runs; $a is one option, or none
        in_mount_ns 'mount --bind "$1/.local/lib/x0ne/bin" "$1/.local/bin"; shift; exec "$@"' sh "$h" \
            env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
            sh "$installer" $a >"$tmp/bin-mount$a.log" 2>&1 || rc=$?
        check "bin-mount$a" "refused (exit $rc), the two named as one directory; no request, the binaries there kept" \
            sh -c "[ '$rc' != 0 ] && grep -qF '$h/.local/bin is $h/.local/lib/x0ne/bin, one directory (by a mount' '$tmp/bin-mount$a.log' && [ ! -s '$tmp/requests' ] && for b in $bins; do grep -q BETA8 '$h/.local/lib/x0ne/bin/'\$b || exit 1; done"
    done
    # The same for ~/.local/lib/x0ne itself mounted on ~/.local/bin: the first of what is compared.
    rc=0
    # shellcheck disable=SC2016 # the text that sh runs
    in_mount_ns 'mount --bind "$1/.local/lib/x0ne" "$1/.local/bin"; shift; exec "$@"' sh "$h" \
        env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
        sh "$installer" >"$tmp/bin-is-lib.log" 2>&1 || rc=$?
    check bin-is-lib "refused (exit $rc): ~/.local/bin and ~/.local/lib/x0ne named as one directory; no request" \
        sh -c "[ '$rc' != 0 ] && grep -qF '$h/.local/bin is $h/.local/lib/x0ne, one directory (by a mount' '$tmp/bin-is-lib.log' && [ ! -s '$tmp/requests' ]"
    # The same for a directory of ~/.local/lib/x0ne whose own name holds a line feed: a list
    # read a line at a time names it in two halves, neither of which is there; find gives
    # the name whole to what compares it.
    h="$tmp/home-bin-mount-lf"
    lfdir=$(printf 'archives\n2019.')
    lfdir=${lfdir%.}
    (umask 022 && mkdir -p "$h/.local/lib/x0ne/$lfdir" "$h/.local/bin")
    : >"$tmp/requests"
    rc=0
    # shellcheck disable=SC2016 # the text that sh runs
    in_mount_ns 'mount --bind "$1" "$2/.local/bin"; shift 2; exec "$@"' sh "$h/.local/lib/x0ne/$lfdir" "$h" \
        env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
        sh "$installer" >"$tmp/bin-mount-lf.log" 2>&1 || rc=$?
    check bin-mount-lf "refused (exit $rc): ~/.local/bin and the directory named by two lines named as one directory; no request" \
        sh -c "[ '$rc' != 0 ] && grep -qxF 'error: $h/.local/bin is $h/.local/lib/x0ne/archives' '$tmp/bin-mount-lf.log' && grep -qF '2019, one directory (by a mount)' '$tmp/bin-mount-lf.log' && [ ! -s '$tmp/requests' ]"
    [ "$rc" != 0 ] || sed 's/^/      /' "$tmp/bin-mount-lf.log"
    # The same under a HOME whose own path holds {}: find puts the name it is at wherever an
    # argument of its -exec holds {}, and ~/.local/bin given as one would be another path
    # there. It reaches the comparison through the environment: refused all the same.
    h="$tmp/home-bin-mount-{}"
    (umask 022 && mkdir -p "$h/.local/lib/x0ne/bin" "$h/.local/bin")
    : >"$tmp/requests"
    rc=0
    # shellcheck disable=SC2016 # the text that sh runs
    in_mount_ns 'mount --bind "$1/.local/lib/x0ne/bin" "$1/.local/bin"; shift; exec "$@"' sh "$h" \
        env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
        sh "$installer" >"$tmp/bin-mount-braces.log" 2>&1 || rc=$?
    # shellcheck disable=SC2016 # the text that sh runs
    check bin-mount-braces "refused (exit $rc) under a HOME named with {}: the two named as one directory; no request" \
        sh -c '[ "$1" != 0 ] && grep -qF "$2/.local/bin is $2/.local/lib/x0ne/bin, one directory (by a mount" "$3" && [ ! -s "$4" ]' sh "$rc" "$h" "$tmp/bin-mount-braces.log" "$tmp/requests"
    [ "$rc" != 0 ] || sed 's/^/      /' "$tmp/bin-mount-braces.log"
else
    echo "skip  bin-mount, uninstall-mount: no mount can be made here (root, and unshare -rm)"
fi
# ── The names of the commands: what is there and is not this script's is not replaced ──
# A name in ~/.local/bin is this script's when it is a link with the text an install gives it,
# ../lib/x0ne/<version>/<name>, or ../lib/x0ne/bin/<name> (0.2.0-beta.8), whether that version
# is still there or not. Such a link is switched without a word. Anything else is refused
# before anything is written: no request, no directory made, no mode changed, no lock taken
# (snapshot: every name under HOME, its type, mode, owner, size, times, and what it holds).
# snapshot <dir>
snapshot() {
    python3 -I - "$1" <<'PY'
import hashlib, os, stat, sys
def line(p):
    s = os.lstat(p)
    held = os.readlink(p) if stat.S_ISLNK(s.st_mode) else hashlib.sha256(open(p, "rb").read()).hexdigest() if stat.S_ISREG(s.st_mode) else ""
    print(repr(p), oct(s.st_mode), s.st_uid, s.st_gid, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, repr(held))
line(sys.argv[1])
for top, dirs, files in os.walk(sys.argv[1]):
    for n in sorted(dirs + files):
        line(os.path.join(top, n))
PY
}
# The words of the refusal, whole: those of the name x0ne are fixed (x0ne Harness's documents
# quote them), and name the option; those of the two other names say to remove it.
no_x0ne() { echo "error: $1 is there and x0ne Engine did not install it. x0ne Harness 0.2.0 installs a command of that name; from 0.2.1 its command is x0ne-code. Nothing was installed. To replace it, run this script again with --replace-x0ne."; }
no_name() { echo "error: $1 is there and x0ne Engine did not install it$2. Nothing was installed. Remove it, then run this script again."; }
beta7_copy=" (or v0.2.0-beta.7 did, which put a copy there, not a link)"
# another <case> <kind> <name>: HOME of that case, with only ~/.local/bin in ~/.local (which
# its group can write: an install would change that), and in it <name>, another program's.
another() {
    h="$tmp/home-$1" at="$tmp/home-$1/.local/bin/$3" led="$tmp/home-$1/opt/$3"
    (umask 022 && mkdir -p "$h/.local/bin" "$h/opt")
    chmod 0775 "$h/.local"
    printf '#!/bin/sh\necho "another %s"\n' "$3" >"$led"
    chmod 0755 "$led"
    case $2 in
        file) cp "$led" "$at" && chmod 0755 "$at" ;;
        link) ln -s "$led" "$at" ;;
        broken) ln -s "$h/opt/gone" "$at" ;;
        by-path) ln -s "$h/.local/lib/x0ne/v$version/$3" "$at" ;;
        other-name) ln -s "../lib/x0ne/v$version/x0ne-engine-cloud" "$at" ;;
        no-version) ln -s "../lib/x0ne/latest/$3" "$at" ;;
        line-feed) ln -s "../lib/x0ne/v$version/$3
" "$at" ;;
    esac
}
# refused_whole <case> <the refusal> [variable ...]: exit 1, that line and no other, no
# request, and HOME as it was.
refused_whole() {
    label=$1 words=$2
    shift 2
    snapshot "$tmp/home-$label" >"$tmp/before"
    : >"$tmp/requests"
    run "$label" "$url/good" "$@"
    snapshot "$tmp/home-$label" >"$tmp/after"
    whole=0
    if cmp -s "$tmp/before" "$tmp/after" && [ ! -s "$tmp/requests" ]; then whole=1; fi
    if [ "$rc" = 1 ] && [ "$whole" = 1 ] && [ "$(cat "$tmp/$label.log")" = "$words" ]; then
        ok "$label: refused before anything is written (exit $rc), HOME as it was, no request: $(cut -c1-90 "$tmp/$label.log")"
    else
        ko "$label: exit $rc, HOME as it was and no request: $whole (1 expected), wanted alone: $words"
        sed 's/^/      /' "$tmp/$label.log"
    fi
}
# Nothing of these names there: installed, with the option or without, which is then not said.
try names-absent installed "Linked $tmp/home-names-absent/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
ARGS=--replace-x0ne
try names-absent-option installed "Linked $tmp/home-names-absent-option/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
check names-absent-option "nothing said to be replaced" sh -c "! grep -qi 'in place of' '$tmp/names-absent-option.log'"
ARGS=
# The links of an install of this script whose version went, and those of 0.2.0-beta.8 whose
# directory went: broken, and this script's: switched without a question.
for v in v0.2.0-beta.9 bin; do
    h="$tmp/home-names-ours-$v"
    (umask 022 && mkdir -p "$h/.local/bin")
    for l in $links; do ln -s "../lib/x0ne/$v/$l" "$h/.local/bin/$l"; done
    try "names-ours-$v" installed "Linked $h/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
    check "names-ours-$v" "the broken links of ../lib/x0ne/$v switched, nothing said to be replaced" \
        sh -c "! grep -qi 'in place of' '$tmp/names-ours-$v.log'"
done
# Another x0ne: a program, a link to one, a broken link, a link by its path to where this
# script installs, and links whose text is close to the one it makes. Refused; with the
# option, replaced by this script's link: what a link led to stays as it was, and the
# next install asks nothing, nor does --uninstall, which removes it.
for k in file link broken by-path other-name no-version line-feed; do
    another "other-x0ne-$k" "$k" x0ne
    refused_whole "other-x0ne-$k" "$(no_x0ne "$at")"
    ARGS=--replace-x0ne
    try "other-x0ne-$k" installed "Linked $at -> ../lib/x0ne/v$version/x0ne, in place of what x0ne Engine did not install" "$url/good"
    ARGS=
    check "other-x0ne-$k" "with --replace-x0ne: what is outside ~/.local kept as it was, the two other names said to replace nothing" \
        sh -c "[ \"\$(sh '$led')\" = 'another x0ne' ] && [ ! -e '$h/opt/gone' ] && [ \"\$(grep -c 'in place of' '$tmp/other-x0ne-$k.log')\" = 1 ]"
done
try other-x0ne-file installed "Linked $tmp/home-other-x0ne-file/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good2"
rc=0
env PATH="$tmp/nogh" HOME="$tmp/home-other-x0ne-file" sh "$installer" --uninstall >"$tmp/other-x0ne-file.uninstall.log" 2>&1 || rc=$?
check other-x0ne-file "then an install without the option, then --uninstall: exit $rc, nothing left in ~/.local/bin" \
    sh -c "[ '$rc' = 0 ] && [ -z \"\$(ls -A '$tmp/home-other-x0ne-file/.local/bin')\" ]"
# Another x0ne-engine or x0ne-engine-proxy: refused, without the words about x0ne, and the
# option does not cover it: it replaces x0ne only.
for l in x0ne-engine x0ne-engine-proxy; do
    for k in file link broken; do
        another "$l-$k" "$k" "$l"
        was=
        [ "$k" != file ] || was=$beta7_copy
        refused_whole "$l-$k" "$(no_name "$at" "$was")"
        ARGS=--replace-x0ne
        refused_whole "$l-$k" "$(no_name "$at" "$was")"
        ARGS=
    done
done
# The layout of 0.2.0-beta.7: copies in ~/.local/bin, which nothing there tells from another's
# program: refused. Once the two are removed by hand (docs/install.md): installed, and
# x0ne-engine-cloud, which no command replaces, and another program stay.
h="$tmp/home-migrate-beta7"
(umask 022 && mkdir -p "$h/.local/bin")
for b in x0ne-engine x0ne-engine-cloud x0ne-engine-proxy other-tool; do printf '#!/bin/sh\necho "%s BETA7"\n' "$b" >"$h/.local/bin/$b"; done
chmod 0755 "$h/.local/bin"/*
refused_whole migrate-beta7 "$(no_name "$h/.local/bin/x0ne-engine" "$beta7_copy")"
rm -f "$h/.local/bin/x0ne-engine" "$h/.local/bin/x0ne-engine-proxy"
try migrate-beta7 installed "Linked $h/.local/bin/x0ne-engine -> ../lib/x0ne/v$version/x0ne-engine" "$url/good"
check migrate-beta7 "the two copies removed by hand; x0ne-engine-cloud and other-tool kept" \
    sh -c "[ -L '$h/.local/bin/x0ne-engine-proxy' ] && grep -q BETA7 '$h/.local/bin/x0ne-engine-cloud' && grep -q BETA7 '$h/.local/bin/other-tool'"
# A directory where a command goes: refused before anything is written, with the option too,
# which removes no directory.
h="$tmp/home-link-dir"
(umask 022 && mkdir -p "$h/.local/bin/x0ne")
: >"$h/.local/bin/x0ne/kept"
for a in '' --replace-x0ne; do
    ARGS=$a
    refused_whole link-dir "error: $h/.local/bin/x0ne is a directory, where the command x0ne goes: remove it, then run this script again. Nothing was installed."
done
ARGS=
# Another x0ne put there while the install is at work: as it takes its lock (read again under
# it), and as it verifies the release, once the archive is on its way (read again before a
# version is put in place). Refused, that program kept, no version installed.
for at_work in mkdir:'*/.x0ne-install.lock' ssh-keygen:'*verify*'; do
    p=${at_work%%:*}
    h="$tmp/home-x0ne-late-$p"
    (umask 022 && mkdir -p "$h/.local/bin")
    run "x0ne-late-$p" "$url/good" PATH="$tmp/late:$tmp/nogh" FAKE_LATE_AT="$p:${at_work#*:}" FAKE_LATE="$h/.local/bin/x0ne"
    check "x0ne-late-$p" "put there by another as $p runs: refused (exit $rc), kept, no version installed, nothing of the install's left" \
        sh -c "[ '$rc' = 1 ] && [ \"\$(tail -n 1 '$tmp/x0ne-late-$p.log')\" = \"\$(printf '%s\n' '$(no_x0ne "$h/.local/bin/x0ne")')\" ] && [ \"\$(cat '$h/.local/bin/x0ne')\" = late ] && [ -z \"\$(ls -A '$h/.local/lib/x0ne')\" ] && [ \"\$(ls -A '$h/.local')\" = \"\$(printf 'bin\nlib')\" ]"
done
# The option is an install's: with --uninstall, refused, nothing removed.
for a in '--uninstall --replace-x0ne' '--replace-x0ne --uninstall'; do
    rc=0
    # shellcheck disable=SC2086 # two options
    env PATH="$tmp/nogh" HOME="$tmp/home-other-x0ne-link" sh "$installer" $a >"$tmp/option-uninstall.log" 2>&1 || rc=$?
    check option-uninstall "$a: refused (exit $rc), the commands kept" \
        sh -c "[ '$rc' = 1 ] && grep -qF -e 'and takes neither --version nor --replace-x0ne' '$tmp/option-uninstall.log' && [ -L '$tmp/home-other-x0ne-link/.local/bin/x0ne' ]"
done
# Of an install beside another's x0ne, a broken link or a program, --uninstall removes what is
# this script's and keeps that name.
for k in broken file; do
    run "uninstall-beside-$k" "$url/good"
    rm -f "$dir/x0ne"
    another "uninstall-beside-$k" "$k" x0ne
    rc=0
    env PATH="$tmp/nogh" HOME="$h" sh "$installer" --uninstall >"$tmp/uninstall-beside-$k.log" 2>&1 || rc=$?
    check "uninstall-beside-$k" "exit $rc: another's x0ne kept and named, all that is this script's removed" \
        sh -c "[ '$rc' = 0 ] && [ ! -e '$h/.local/lib/x0ne' ] && [ \"\$(ls -A '$h/.local/bin')\" = x0ne ] && grep -q '^Kept $at: ' '$tmp/uninstall-beside-$k.log'"
done
# A stale name where the installer makes a command's link before it renames it (a file left
# by an install that was killed, under the same process ID, made by the sh that becomes the
# installer): that command is not linked, the install says so, and the name, which it did
# not make, is kept; once it is removed, the next install goes through.
mkdir "$tmp/stalesh"
cat >"$tmp/stalesh/sh" <<'STALESH'
#!/bin/sh
# TEST sh: makes $FAKE_STALE_DIR/$FAKE_STALE_NAME.<its process ID> (.x0ne-link by default), a
# file, then becomes sh.
umask 022
mkdir -p "$FAKE_STALE_DIR"
echo stale >"$FAKE_STALE_DIR/${FAKE_STALE_NAME:-.x0ne-link}.$$"
exec sh "$@"
STALESH
chmod 0755 "$tmp/stalesh/sh"
SH="$tmp/stalesh/sh"
run link-stale "$url/good" FAKE_STALE_DIR="$tmp/home-link-stale/.local/bin"
SH='sh'
check link-stale "refused (exit $rc) at the first link, the stale name kept as it was" \
    sh -c "[ '$rc' != 0 ] && grep -qF 'the link of x0ne could not be made as $tmp/home-link-stale/.local/bin/.x0ne-link.' '$tmp/link-stale.log' && grep -qF '(that name left there: remove it)' '$tmp/link-stale.log' && [ \"\$(cat '$tmp/home-link-stale/.local/bin/'.x0ne-link.*)\" = stale ] && [ ! -e '$tmp/home-link-stale/.local/bin/x0ne' ]"
rm -f "$tmp/home-link-stale/.local/bin"/.x0ne-link.*
try link-stale installed "Linked $tmp/home-link-stale/.local/bin/x0ne -> " "$url/good"
# The same for the name under which a file is linked in its release's directory before it is
# renamed onto its own (.x0ne-new.<process ID>): the install stops at the first file, says
# so, links no command, and keeps that name, which it did not make.
SH="$tmp/stalesh/sh"
run release-stale "$url/good" FAKE_STALE_DIR="$tmp/home-release-stale/.local/lib/x0ne/v$version" FAKE_STALE_NAME=.x0ne-new
SH='sh'
check release-stale "refused (exit $rc) at the first file, the stale name kept as it was, no command linked" \
    sh -c "[ '$rc' != 0 ] && grep -qF 'cannot link $receipt into $ldir/v$version (' '$tmp/release-stale.log' && [ \"\$(cat '$ldir/v$version/'.x0ne-new.*)\" = stale ] && [ ! -e '$dir/x0ne' ] && [ ! -L '$dir/x0ne' ]"
rm -f "$ldir/v$version"/.x0ne-new.*
try release-stale installed "Linked $tmp/home-release-stale/.local/bin/x0ne -> " "$url/good"
# ~/.local/bin that does not let a name be made in it (0555, as an ordinary user): the link
# of the first command cannot be made, and the refusal gives ln's own words: it does not say
# that the name is taken.
if [ "$me" != 0 ]; then
    (umask 022 && mkdir -p "$tmp/home-bin-readonly/.local/bin")
    chmod 0555 "$tmp/home-bin-readonly/.local/bin"
    run bin-readonly "$url/good" LC_ALL=C
    chmod 0755 "$tmp/home-bin-readonly/.local/bin" 2>/dev/null || true
    check bin-readonly "refused (exit $rc) at the first command's link, with ln's own words (Permission denied), not 'is taken'" \
        sh -c "[ '$rc' != 0 ] && grep -qF 'the link of x0ne could not be made as $dir/.x0ne-link.' '$tmp/bin-readonly.log' && grep -qF 'Permission denied' '$tmp/bin-readonly.log' && ! grep -qF 'is taken' '$tmp/bin-readonly.log' && [ ! -e '$home/.local/$lockname' ] && ! ls -d '$ldir'/.install.* >/dev/null 2>&1"
fi
# A signal as soon as ln made a link, before the script noted its name: of a file in its
# release's directory, of a command in ~/.local/bin; and as soon as mkdir made the work
# directory, before it is seen private and noted. None is taken there: the install goes on,
# and nothing is left (try), no link under its first name, no work directory.
SH="$tmp/pidsh/sh"
try link-file-TERM installed "Linked $tmp/home-link-file-TERM/.local/bin/x0ne -> " "$url/good" PATH="$tmp/fakeln:$tmp/nogh" FAKE_LN_TERM='*/.x0ne-new.*' FAKE_PID_FILE="$tmp/link.pid"
try link-command-TERM installed "Linked $tmp/home-link-command-TERM/.local/bin/x0ne -> " "$url/good" PATH="$tmp/fakeln:$tmp/nogh" FAKE_LN_TERM='*/.x0ne-link.*' FAKE_PID_FILE="$tmp/link.pid"
try work-TERM installed "Linked $tmp/home-work-TERM/.local/bin/x0ne -> " "$url/good" PATH="$tmp/fakelock:$tmp/nogh" FAKE_MKDIR_TERM='*/.install.*' FAKE_PID_FILE="$tmp/link.pid"
SH='sh'
# The link made, its rename onto the command's name failing: refused, and that link, which
# the installer made, removed (try: nothing left).
try link-rename-fails refused "could not be made its link" "$url/good" PATH="$tmp/fakemv:$tmp/nogh" FAKE_MV=linkfail
# The link made for a command must lead to the program just installed, a regular file that
# can run, before it takes the command's name: one that does not (a fake ln that makes it
# with another text) stops the install there, with what the release's directory now holds
# said, the three commands of the version before as they were, and that link removed.
ARGS="--version 0.0.1-test"
run link-astray "$url/good"
ARGS=
run link-astray "$url/good" PATH="$tmp/fakeln:$tmp/nogh" FAKE_LN=astray
astray_kept=0
if linked "$dir" v0.0.1-test && ! left "$home"; then astray_kept=1; fi
check link-astray "refused (exit $rc) at the first command, whose link does not lead to the program installed; the three commands lead to v0.0.1-test still, nothing left ($astray_kept)" \
    sh -c "[ '$rc' != 0 ] && [ '$astray_kept' = 1 ] && grep -qF 'installed in $ldir/v$version, but the link made for x0ne in $dir does not lead to $ldir/v$version/x0ne, a program that can run' '$tmp/link-astray.log' && grep -qF 'The command x0ne was left as it was.' '$tmp/link-astray.log' && ! grep -q '^Linked ' '$tmp/link-astray.log'"
# A link that leads to a program that runs, and is another's (the version before): refused alike.
run link-astray "$url/good" PATH="$tmp/fakeln:$tmp/nogh" FAKE_LN=older
astray_kept=0
if linked "$dir" v0.0.1-test && ! left "$home"; then astray_kept=1; fi
check link-astray "refused (exit $rc) alike when the link leads to the program of the version before; the three commands as they were ($astray_kept)" \
    sh -c "[ '$rc' != 0 ] && [ '$astray_kept' = 1 ] && grep -qF 'but the link made for x0ne in $dir does not lead to $ldir/v$version/x0ne' '$tmp/link-astray.log' && ! grep -q '^Linked ' '$tmp/link-astray.log'"
try link-astray installed "Linked $tmp/home-link-astray/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
# The same with a real mount (as root, where unshare allows one): ~/.local/bin under a mount
# that follows no symbolic link (nosymfollow), where a link can be made and renamed, and
# leads nowhere. Refused at the first command, none linked.
if [ "$can_mount" = 1 ]; then
    h="$tmp/home-link-nosymfollow"
    (umask 022 && mkdir -p "$h/.local/bin")
    rc=0
    # shellcheck disable=SC2016 # the text that sh runs
    in_mount_ns '{ mount --bind "$1" "$1" && mount -o remount,bind,nosymfollow "$1"; } 2>/dev/null || exit 99; shift; exec "$@"' sh "$h/.local/bin" \
        env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
        sh "$installer" >"$tmp/link-nosymfollow.log" 2>&1 || rc=$?
    if [ "$rc" = 99 ]; then
        echo "skip  link-nosymfollow: no mount with nosymfollow can be made here"
    else
        check link-nosymfollow "refused (exit $rc) under a mount that follows no link: the link made for x0ne does not lead to its program; no command linked, nothing left" \
            sh -c "[ '$rc' != 0 ] && grep -qF 'but the link made for x0ne in $h/.local/bin does not lead to $h/.local/lib/x0ne/v$version/x0ne' '$tmp/link-nosymfollow.log' && grep -qF 'nosymfollow' '$tmp/link-nosymfollow.log' && [ -z \"\$(ls -A '$h/.local/bin')\" ] && [ -x '$h/.local/lib/x0ne/v$version/x0ne' ]"
        [ "$rc" != 0 ] || sed 's/^/      /' "$tmp/link-nosymfollow.log"
    fi
fi
# A HOME whose own path holds {} (which find reads in the arguments of its -exec): installed,
# then all of it removed.
try "braces-{}" installed "Linked $tmp/home-braces-{}/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
rc=0
env PATH="$tmp/nogh" HOME="$home" sh "$installer" --uninstall >"$tmp/braces.uninstall.log" 2>&1 || rc=$?
# shellcheck disable=SC2016 # the text that sh runs
check braces "--uninstall under that HOME: exit $rc, the commands and ~/.local/lib/x0ne removed" \
    sh -c '[ "$1" = 0 ] && [ ! -e "$2/.local/lib/x0ne" ] && [ -z "$(ls -A "$2/.local/bin")" ]' sh "$rc" "$home"
# The directory the installer is started from is not used: from one that cannot be opened
# (0000; not as root, who opens it all the same), it installs and uninstalls. (GNU find
# fails where it cannot come back to the directory it started in: the script runs it from /.)
if [ "$me" != 0 ]; then
    mkdir "$tmp/closed"
    mkdir -m 0755 "$tmp/home-cwd-closed"
    rc=0
    (cd "$tmp/closed" && chmod 0000 . && env PATH="$tmp/nogh" HOME="$tmp/home-cwd-closed" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
        sh "$installer") >"$tmp/cwd-closed.log" 2>&1 || rc=$?
    closed_linked=0
    ! linked "$tmp/home-cwd-closed/.local/bin" "v$version" || closed_linked=1
    chmod 0700 "$tmp/closed"
    closed_rc=0
    (cd "$tmp/closed" && chmod 0000 . && env PATH="$tmp/nogh" HOME="$tmp/home-cwd-closed" sh "$installer" --uninstall) >"$tmp/cwd-closed.uninstall.log" 2>&1 || closed_rc=$?
    chmod 0700 "$tmp/closed"
    check cwd-closed "started from a directory that cannot be opened: installed (exit $rc, the commands linked: $closed_linked), then uninstalled (exit $closed_rc)" \
        sh -c "[ '$rc' = 0 ] && [ '$closed_linked' = 1 ] && [ '$closed_rc' = 0 ] && [ ! -e '$tmp/home-cwd-closed/.local/lib/x0ne' ] && [ -z \"\$(ls -A '$tmp/home-cwd-closed/.local/bin')\" ]"
    { [ "$rc" = 0 ] && [ "$closed_rc" = 0 ]; } || sed 's/^/      /' "$tmp/cwd-closed.log" "$tmp/cwd-closed.uninstall.log"
fi
# Three installs at once, in one HOME whose directories are there: each ends installed, or
# refused by the lock another one holds, and by nothing else; then the commands lead to
# v$version, whose files are the release's, and nothing of the installers' own is left.
h="$tmp/home-together"
(umask 022 && mkdir -p "$h/.local/lib/x0ne" "$h/.local/bin")
together=
for i in 1 2 3; do
    (
        t_rc=0
        env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
            sh "$installer" >"$tmp/together-$i.log" 2>&1 || t_rc=$?
        echo "$t_rc" >"$tmp/together-$i.rc"
    ) &
    together="$together $!"
done
# shellcheck disable=SC2086 # the list of process ids
wait $together
t_ok=0 t_bad=0
for i in 1 2 3; do
    case "$(cat "$tmp/together-$i.rc")" in
        0) t_ok=$((t_ok + 1)) ;;
        1) grep -qF "$h/.local/$lockname is there: another install or uninstall is at work" "$tmp/together-$i.log" || t_bad=$((t_bad + 1)) ;;
        *) t_bad=$((t_bad + 1)) ;;
    esac
done
t_links=1
for l in $links; do [ "$(readlink "$h/.local/bin/$l")" = "../lib/x0ne/v$version/$l" ] || t_links=0; done
if [ "$t_ok" -ge 1 ] && [ "$t_bad" = 0 ] && [ "$t_links" = 1 ] && same_files "$h/.local/lib/x0ne/v$version" && ! left "$h"; then
    ok "together: three installs at once, $t_ok installed, the others refused by the lock; the commands lead to v$version, the release's files, nothing left"
else
    ko "together: $t_ok installed, $t_bad failed otherwise, links $t_links"
    for i in 1 2 3; do sed 's/^/      /' "$tmp/together-$i.log"; done
fi

# ── The archive ──────────────────────────────────────────────────────────────
# After its checksum, before extraction: anything but the regular files the release packs,
# in its top directory, refused; a directory entry under the name of a program too (its name
# is listed as the file's would be: the installed command would be a directory).
entry="holds an entry that is not a regular file, as the release packs it: "
for c in "crafted-symlink:${entry}l" "crafted-hardlink:${entry}h" "crafted-chardev:${entry}c" \
    "crafted-fifo:${entry}p" "crafted-dirproxy:${entry}d" \
    "crafted-extra:holds the name x0ne-engine-$target/extra, which the release does not pack" \
    "crafted-dotdot:holds the name ../escape" "crafted-absolute:holds the name /escape" \
    "crafted-dotslash:holds the name ./x0ne-engine-$target/" "flat:holds the name ./, which the release does not pack" \
    "noproxy:holds no entry x0ne-engine-$target/x0ne-engine-proxy." "nox0ne:holds no entry x0ne-engine-$target/x0ne." \
    "crafted-missingdocs:holds no entry x0ne-engine-$target/" "crafted-notopdir:holds no entry x0ne-engine-$target/." \
    "crafted-dupcloud:holds the name x0ne-engine-$target/x0ne-engine-cloud twice"; do
    try "archive-${c%%:*}" refused "${c#*:}" "$url/${c%%:*}"
done
# The detailed listing cut short, its status lost in a pipeline before: refused.
try archive-listing-cut refused "cannot list $asset (tar)" "$url/good" PATH="$tmp/tarcut:$tmp/nogh" FAKE_TAR=cut
# Cut short with exit 0: fewer entries than names, refused.
try archive-listing-short refused "holds a detailed listing of 1 lines, not 9" "$url/good" PATH="$tmp/tarcut:$tmp/nogh" FAKE_TAR=short
# TAR_OPTIONS, which GNU tar reads first, is not passed on: a member excluded from the listing
# and the extraction, or a listing made verbose, change nothing.
try env-tar-exclude installed "Installed $tmp/home-env-tar-exclude/.local/lib/x0ne/v$version" "$url/good" TAR_OPTIONS=--exclude=NOTICE
check env-tar-exclude "the eight files, NOTICE among them, byte for byte, and the receipt" same_files "$ldir/v$version"
try env-tar-verbose installed "Installed $tmp/home-env-tar-verbose/.local/lib/x0ne/v$version" "$url/good" TAR_OPTIONS=--verbose
check archive-crafted-dotdot "nothing named escape made" sh -c "[ ! -e '$tmp/home-archive-crafted-dotdot/.local/lib/escape' ] && [ ! -e '$tmp/home-archive-crafted-dotdot/.local/lib/x0ne/escape' ]"
# Modes and owners are the installer's: no setuid bit, no write but the owner's, the files
# of whoever runs it (as root, GNU tar would keep the archive's owner and modes).
# shellcheck disable=SC2317 # called through check
plain_modes() {
    for b in $bins; do [ "$(mode "$ldir/v$version/$b")" = -rwxr-xr-x ] || return 1; done
}
try archive-setuid installed "Installed $tmp/home-archive-setuid/.local/lib/x0ne/v$version" "$url/crafted-setuid"
check archive-setuid "the binaries -rwxr-xr-x, whatever the archive said (4755)" plain_modes
try archive-groupw installed "Installed $tmp/home-archive-groupw/.local/lib/x0ne/v$version" "$url/crafted-groupw"
check archive-groupw "the binaries -rwxr-xr-x, whatever the archive said (0777)" plain_modes
try archive-owner installed "Installed $tmp/home-archive-owner/.local/lib/x0ne/v$version" "$url/crafted-owner"
check archive-owner "every file the installer's (uid $me), not the archive's (4242)" \
    test -z "$(find "$ldir/v$version" ! -user "$me")"
try archive-proxy0644 installed "Installed $tmp/home-archive-proxy0644/.local/lib/x0ne/v$version" "$url/crafted-proxy0644"
check archive-proxy0644 "the binaries -rwxr-xr-x, x0ne-engine-proxy too (0644 in the archive)" plain_modes
# The top directory of mode 0000 in the archive: the installer gives it a mode it can use
# (the files are taken out of it, and it is removed with the work directory).
try archive-top000 installed "Installed $tmp/home-archive-top000/.local/lib/x0ne/v$version" "$url/crafted-top000"
# kept <label> <releases URL> <line> [VAR=value ...]: a good install, then one from that URL
# (with those variables), refused with <line>: the first install's files and links as they
# were.
kept() {
    k_label=$1 k_site=$2 k_line=$3
    shift 3
    run "$k_label" "$url/good"
    k_before=$(sha "$ldir/v$version/x0ne-engine" 2>/dev/null || echo none)
    run "$k_label" "$k_site" "$@"
    set -- "$k_label" "$k_site" "$k_line"
    k_after=$(sha "$ldir/v$version/x0ne-engine" 2>/dev/null || echo none)
    k_links=1
    linked "$dir" "v$version" || k_links=0
    if [ "$rc" != 0 ] && grep -qF -e "$3" "$tmp/$1.log" && [ "$k_before" != none ] && [ "$k_before" = "$k_after" ] && [ "$k_links" = 1 ] && ! left "$home"; then
        ok "$1: refused (exit $rc), the previous install untouched: $(grep -F -e "$3" "$tmp/$1.log" | head -n 1 | cut -c1-100)"
    else
        ko "$1: exit $rc, the previous install's x0ne-engine $k_before then $k_after, links $k_links; expected a refusal with \"$3\""
        sed 's/^/      /' "$tmp/$1.log"
    fi
}
kept does-not-run "$url/broken" "the downloaded x0ne does not run on this machine"
kept no-version-line "$url/refusedengine" "the downloaded x0ne --version printed no line \"x0ne-engine $version\""
kept archive-after-install "$url/crafted-symlink" "${entry}l"
# The same version again, the first rename failing: the previous install as it was.
kept reinstall-first-rename-fails "$url/good2" "cannot rename x0ne into" PATH="$tmp/fakemv:$tmp/nogh" FAKE_MV=fail FAKE_MV_AT=x0ne
# The same version again, the rename of its third file failing, or the installer stopped
# there (SIGTERM): the version is never away. Its eight files are there, each the previous
# one or the new one, whole; the commands lead to it and x0ne runs; nothing of the
# installer's own is left; and the next install completes it.
# halfway <label> <VAR=value ...>: a good install, which must succeed, then one of the other
# archive of that version with those variables. Each file is told by its SHA-256: that of the
# second archive (new), that of the install before (previous), or neither (not whole); and
# the x0ne the commands lead to must still print the line of x0ne-engine. half_run does the
# runs and sets, without a verdict: h_prep, the status of the install before; h_rc, that of
# the run stopped; h_new and h_old; h_good, 1 when all of the above holds and the next
# install completes it, with status 0.
mkdir "$tmp/x2"
tar -xzf "$good2rel/$asset" -C "$tmp/x2"
for f in $bins $docs; do sha "$tmp/x2/x0ne-engine-$target/$f"; done >"$tmp/good2.sha"
half_run() {
    h_label=$1
    shift
    run "$h_label" "$url/good"
    h_prep=$rc
    for f in $bins $docs; do sha "$ldir/v$version/$f" 2>/dev/null || echo none; done >"$tmp/$h_label.before"
    run "$h_label" "$url/good2" PATH="$tmp/fakemv:$tmp/nogh" "$@"
    cp "$tmp/$h_label.log" "$tmp/$h_label.stopped.log"
    h_rc=$rc h_good=1 h_old=0 h_new=0 h_n=0
    [ "$h_prep" = 0 ] || h_good=0
    for f in $bins $docs; do
        h_n=$((h_n + 1))
        h_sha=$(sha "$ldir/v$version/$f" 2>/dev/null || echo missing)
        if [ "$h_sha" = "$(sed -n "${h_n}p" "$tmp/good2.sha")" ]; then
            h_new=$((h_new + 1))
        elif [ "$h_sha" = "$(sed -n "${h_n}p" "$tmp/$h_label.before")" ]; then
            h_old=$((h_old + 1))
        else
            h_good=0
        fi
    done
    linked "$dir" "v$version" || h_good=0
    "$dir/x0ne" --version >"$tmp/$h_label.ran" 2>&1 || h_good=0
    awk -v v="$version" '$1 == "x0ne-engine" && $2 == v { found = 1 } END { exit !found }' "$tmp/$h_label.ran" || h_good=0
    ! left "$home" || h_good=0
    [ "$h_rc" != 0 ] && [ "$h_new" = 2 ] && [ "$h_old" = 6 ] || h_good=0
    run "$h_label" "$url/good2"
    h_n=0
    for f in $bins $docs; do
        h_n=$((h_n + 1))
        [ "$(sha "$ldir/v$version/$f" 2>/dev/null)" = "$(sed -n "${h_n}p" "$tmp/good2.sha")" ] || h_good=0
    done
    [ "$rc" = 0 ] || h_good=0
}
halfway() {
    half_run "$@"
    if [ "$h_good" = 1 ]; then
        ok "$h_label: stopped (exit $h_rc) at the third rename: $h_new files the new ones, $h_old the previous ones, the commands lead to them and x0ne runs, nothing left; the next install completes it"
    else
        ko "$h_label: the install before exit $h_prep; then exit $h_rc, $h_new new and $h_old previous files of 8 (expected 2 and 6), then exit $rc"
        sed 's/^/      /' "$tmp/$h_label.log" "$tmp/$h_label.ran"
    fi
}
halfway reinstall-mv-fails FAKE_MV=fail
# What it says then is what happened: the files before that one are renamed already, and the
# commands, whose links were not changed, lead to them (never "no command was changed").
# And it does not tell to remove what is at that name, which may be the file that works: mv's
# own error is what there is to resolve (a directory there is the one thing to remove).
check reinstall-mv-fails "the refusal names the file, says that those before it are renamed and that no link was changed; not to remove what is at that name" \
    sh -c "grep -qF 'cannot rename x0ne-engine-cloud into $ldir/v$version (mv'\"'\"'s error is above): the install stopped at that file. Those before it are renamed there already, and no link was changed' '$tmp/reinstall-mv-fails.stopped.log' && ! grep -qF 'no command was changed' '$tmp/reinstall-mv-fails.stopped.log' && ! grep -qF 'Remove what is at that name' '$tmp/reinstall-mv-fails.stopped.log' && grep -qF 'Resolve that error (a directory at that name: remove it), then run this script again.' '$tmp/reinstall-mv-fails.stopped.log'"
# The hard link of the third file failing (no room for one more name, say): the same.
halfway reinstall-ln-fails PATH="$tmp/fakeln:$tmp/nogh" FAKE_LN=fail FAKE_LN_AT=x0ne-engine-cloud
check reinstall-ln-fails "the refusal names the file, says that those before it are renamed and that no link of a command was changed" \
    sh -c "grep -qF 'cannot link x0ne-engine-cloud into $ldir/v$version (ln: TEST failure): the install stopped at that file; those before it are renamed there already, and no link of a command was changed' '$tmp/reinstall-ln-fails.stopped.log'"
# A sh for the cases that send a signal: with FAKE_SIG (HUP, INT, QUIT, PIPE or TERM), the
# installer starts with that signal at its default (FAKE_SIG_STATE=default) or ignored
# (ignored), set by GNU env; without FAKE_SIG, in the state this run was started with.
mkdir "$tmp/sigsh"
cat >"$tmp/sigsh/sh" <<'SIGSH'
#!/bin/sh
# TEST sh, see above.
[ -n "${FAKE_SIG:-}" ] || exec sh "$@"
case ${FAKE_SIG_STATE:-} in
    default) exec env "--default-signal=$FAKE_SIG" sh "$@" ;;
    ignored) exec env "--ignore-signal=$FAKE_SIG" sh "$@" ;;
esac
echo "TEST sh: FAKE_SIG_STATE is neither default nor ignored: ${FAKE_SIG_STATE:-unset}" >&2
exit 2
SIGSH
chmod 0755 "$tmp/sigsh/sh"
# expect_signal <hup|int|quit|pipe|term> [default|ignored]: the exit status of a run that the
# fake mv sent that signal at a rename before it failed, in e_rc, and why, in e_why. In the
# state given (set by GNU env), or else in the one this run was started with, which the
# installer inherits. Taken: 130, the installer's trap. Ignored on entry: 1, the rename's
# failure, since POSIX leaves a script no way to take a signal ignored on entry; nothing is
# left all the same (halfway holds both to that).
expect_signal() {
    sig_of "$1"
    e_state=${2:-} e_from="on entry, set by env --default-signal"
    [ "$e_state" != ignored ] || e_from="on entry, set by env --ignore-signal"
    if [ -z "$e_state" ]; then
        e_state=default e_from="on entry to this run"
        ! ignored_on_entry "$1" || e_state=ignored
    fi
    if [ "$e_state" = ignored ]; then
        e_rc=1 e_why="1, the rename's failure: SIG$s_name was ignored $e_from, and POSIX leaves a script no way to take a signal ignored on entry"
    else
        e_rc=130 e_why="130, SIG$s_name taken (at its default $e_from)"
    fi
}
halfway reinstall-term FAKE_MV=term
expect_signal term
check reinstall-term "the exit status of a run a signal stopped is $e_why" test "$h_rc" = "$e_rc"
# Stopped there by the other signals a script can catch: an interrupt (SIGINT), a terminal
# that closes (SIGHUP), SIGQUIT, a reader of its output that leaves (SIGPIPE). The same:
# nothing of the installer's own is left, its lock least of all, which would refuse the next
# install.
for sig in int hup quit pipe; do
    halfway "reinstall-$sig" FAKE_MV="$sig"
    expect_signal "$sig"
    check "reinstall-$sig" "the exit status is $e_why" test "$h_rc" = "$e_rc"
done
# Each of the five again in both states, whatever this run was started with: set to its
# default, taken (130); and ignored, as a runner may start its steps (1, nothing left). Where
# env cannot set them (busybox), the state this run was started with only, said.
if [ -n "$sig_forced" ]; then
    for sig in term int hup quit pipe; do
        sig_of "$sig"
        for state in default ignored; do
            SH="$tmp/sigsh/sh"
            halfway "reinstall-$sig-$state" FAKE_MV="$sig" FAKE_SIG="$s_name" FAKE_SIG_STATE="$state"
            SH='sh'
            expect_signal "$sig" "$state"
            check "reinstall-$sig-$state" "the exit status is $e_why" test "$h_rc" = "$e_rc"
        done
    done
else
    echo "skip  reinstall-<signal>-default, reinstall-<signal>-ignored: this env has no --default-signal or --ignore-signal (GNU coreutils 8.31 or later; busybox has neither): the five signals in the state this run was started with only (ignored:${sig_ignored:- none})"
fi
# The checks of the exit status above, on copies of install.sh that break the trap they hold
# to, as a later change could: each trap 'exit 130' without PIPE (SIGPIPE stays ignored, from
# the trap '' before it), and none of those traps (the five stay ignored). Each signal sent
# at a rename, taken (set to its default by GNU env, else as this run was started), the check
# must go red for those the copy breaks and stay green for the others; and each run must be
# seen to reach that signal.
# witness_case <label> <signal> <broken|kept> [VAR=value ...]: the copy $installer names, as
# halfway runs it (with those variables too); its verdict in w_ok (1: what is expected of the
# copy) and w_why. Always: the install before succeeded (exit 0), the fake mv sent the signal
# at the rename of the third file (its mark: the signal and $ldir/v<version>/x0ne-engine-cloud,
# read then removed), and the state halfway holds to (2 files new, 6 previous, the commands
# lead to them and x0ne runs, nothing left, the next install completes it). A copy that
# breaks the signal: exit 1 and the rename's refusal (the check of 130 goes red); one that
# keeps it: 130.
witness_case() {
    wc_label=$1 wc_sig=$2 wc_want=$3
    shift 3
    sig_of "$wc_sig"
    rm -f "$tmp/mv.mark"
    SH="$tmp/sigsh/sh"
    half_run "$wc_label" FAKE_MV="$wc_sig" FAKE_MV_MARK="$tmp/mv.mark" FAKE_SIG="${sig_forced:+$s_name}" FAKE_SIG_STATE=default "$@"
    SH='sh'
    expect_signal "$wc_sig" "${sig_forced:+default}"
    wc_mark=$(cat "$tmp/mv.mark" 2>/dev/null) || wc_mark=
    rm -f "$tmp/mv.mark"
    w_ok=0
    if [ "$h_prep" != 0 ]; then
        w_why="the install before failed (exit $h_prep): the signal was never tried"
    elif [ "$wc_mark" != "$s_name $ldir/v$version/x0ne-engine-cloud" ]; then
        w_why="exit $h_rc, but the fake mv sent no SIG$s_name at the rename of x0ne-engine-cloud (mark: ${wc_mark:-none})"
    elif [ "$h_good" != 1 ]; then
        w_why="exit $h_rc, $h_new new and $h_old previous files of 8 (expected 2 and 6), then exit $rc: not the state of a run stopped at the third rename"
    elif [ "$wc_want" = broken ]; then
        if [ "$h_rc" = 1 ] && [ "$h_rc" != "$e_rc" ] && grep -qF "cannot rename x0ne-engine-cloud into $ldir/v$version (mv's error is above): the install stopped at that file" "$tmp/$wc_label.stopped.log"; then
            w_ok=1 w_why="SIG$s_name sent at the third rename, not taken: exit 1 and the rename's refusal, 2 new and 6 previous files, nothing left; the check of reinstall-$wc_sig ($e_rc) goes red"
        else
            w_why="SIG$s_name sent at the third rename: exit $h_rc, not 1 with the rename's refusal: the check of reinstall-$wc_sig does not see the copy's trap"
        fi
    elif [ "$h_rc" = "$e_rc" ]; then
        w_ok=1 w_why="SIG$s_name sent at the third rename: exit $h_rc still, the copy keeps it"
    else
        w_why="SIG$s_name sent at the third rename: exit $h_rc, not $e_rc, though the copy keeps it"
    fi
}
# witness <label> <sed program> <signals the copy breaks>
witness() {
    w_label=$1 w_prog=$2 w_broken=$3
    sed "$w_prog" "$installer" >"$tmp/witness-$w_label.sh"
    if ! grep -qF "trap 'exit 130' HUP INT QUIT PIPE TERM" "$installer" || grep -qF "trap 'exit 130' HUP INT QUIT PIPE TERM" "$tmp/witness-$w_label.sh"; then
        ko "witness $w_label: install.sh holds no trap 'exit 130' HUP INT QUIT PIPE TERM, or the copy holds one still"
        return
    fi
    w_was=$installer
    installer=$tmp/witness-$w_label.sh
    for sig in term int hup quit pipe; do
        sig_of "$sig"
        if [ -z "$sig_forced" ] && ignored_on_entry "$sig"; then
            echo "skip  witness-$w_label-$sig: SIG$s_name was ignored on entry to this run, and this env cannot set it to its default"
            continue
        fi
        case " $w_broken " in
            *" $sig "*) witness_case "witness-$w_label-$sig" "$sig" broken ;;
            *) witness_case "witness-$w_label-$sig" "$sig" kept ;;
        esac
        if [ "$w_ok" = 1 ]; then
            ok "witness-$w_label-$sig: $w_why"
        else
            ko "witness-$w_label-$sig: $w_why"
            sed 's/^/      /' "$tmp/witness-$w_label-$sig.stopped.log"
        fi
    done
    installer=$w_was
}
witness nopipe "s/^\( *trap 'exit 130' HUP INT QUIT\) PIPE TERM\$/\1 TERM/" pipe
witness notrap "/^ *trap 'exit 130' HUP INT QUIT PIPE TERM\$/d" "term int hup quit pipe"
# The witness itself, on runs of the copy without traps that never reach the signal, as a
# later change of these tests could make them: the download fails before any rename (a fake
# head that fails), or the fake mv fails at that rename without sending the signal
# (FAKE_MV=fail), exit 1 and the rename's refusal as a copy without traps gives. Neither
# tried the trap: the witness must report it, not take it for a detection. The signal: one
# this run can have taken.
wp_sig=
for s in pipe term int hup quit; do
    if [ -n "$sig_forced" ] || ! ignored_on_entry "$s"; then
        wp_sig=$s
        break
    fi
done
# witness_planted <label> <VAR=value ...>
witness_planted() {
    if [ -z "$wp_sig" ]; then
        echo "skip  witness check, $1: the five signals were ignored on entry to this run, and this env cannot set them to their default"
        return
    fi
    wp_label=$1
    shift
    wp_was=$installer
    installer=$tmp/witness-notrap.sh
    witness_case "witness-planted-$wp_label" "$wp_sig" broken "$@"
    installer=$wp_was
    if [ "$w_ok" = 0 ]; then
        ok "witness check, $wp_label: reported ($w_why)"
    else
        ko "witness check, $wp_label: not reported ($w_why)"
    fi
}
witness_planted download-fails PATH="$tmp/fakemv:$tmp/headfake:$tmp/nogh" FAKE_HEAD=fails
witness_planted mv-never-signals FAKE_MV=fail
# The release's own directory, when it is there before, is held as the four above it. Not
# yours (a mount made with uid=: here a fake ls), or a link: refused, the previous install
# as it was, nothing written where the link leads. One that its group or others can write:
# given chmod go-w, which is said, then filled.
kept release-foreign "$url/good2" "/v$version belongs to uid 4242: " \
    PATH="$tmp/uidls:$tmp/nogh" FAKE_LS_FOREIGN="$tmp/home-release-foreign/.local/lib/x0ne/v$version"
h="$tmp/home-release-link"
(umask 022 && mkdir -p "$h/.local/lib/x0ne" "$h/.local/bin" "$tmp/release-elsewhere")
ln -s "$tmp/release-elsewhere" "$h/.local/lib/x0ne/v$version"
try release-link refused "$h/.local/lib/x0ne/v$version is a link: the install uses the directories themselves" "$url/good"
check release-link "nothing made where the link leads" test -z "$(ls -A "$tmp/release-elsewhere")"
# A directory there under the name of one of the eight files: no rename replaces it, and
# nothing is moved into it: refused at that file, the directory as it was.
run release-dir-at-name "$url/good"
{ rm -f "$ldir/v$version/x0ne-engine-proxy" && mkdir "$ldir/v$version/x0ne-engine-proxy"; } 2>/dev/null || true
run release-dir-at-name "$url/good2"
check release-dir-at-name "refused (exit $rc) at x0ne-engine-proxy; the directory of that name still empty; nothing of the installer's left" \
    sh -c "[ '$rc' != 0 ] && grep -qF 'cannot rename x0ne-engine-proxy into $ldir/v$version' '$tmp/release-dir-at-name.log' && [ -d '$ldir/v$version/x0ne-engine-proxy' ] && [ -z \"\$(ls -A '$ldir/v$version/x0ne-engine-proxy')\" ] && ! ls -d '$ldir'/.install.* >/dev/null 2>&1"
run release-open "$url/good"
chmod 0777 "$ldir/v$version" 2>/dev/null || true
try release-open installed "Removed the write permission of group and others on $tmp/home-release-open/.local/lib/x0ne/v$version (chmod go-w; it was drwxrwxrwx)" "$url/good2"
# A file reaches its name in the release's directory by a hard link made there from the work
# directory, then a rename in that directory, never by a copy: link(2) fails across a mount
# point, whatever is mounted there (another filesystem, or a directory of the same one,
# which has its device number), where mv would copy each file, and a copy that is stopped
# leaves a file cut short. Here a fake ln with that error, and with the error of a filesystem
# without hard links: refused at the first file, before any is put there, the previous
# install as it was, and the refusal says what the directory must be.
kept release-other-fs "$url/good2" "cannot link $receipt into $tmp/home-release-other-fs/.local/lib/x0ne/v$version (ln: TEST: failed to create hard link: Invalid cross-device link)" \
    PATH="$tmp/fakeln:$tmp/nogh" FAKE_LN=xdev
check release-other-fs "the refusal says: by a hard link and a rename, never by a copy; what refuses that link; else ln's error to resolve" \
    grep -qF "A file gets its name there by a hard link and a rename, never by a copy: that link is refused across a mount point or a subvolume, and by a filesystem without hard links (then install elsewhere, with the Debian package (docs/install.md)). Else resolve ln's error" "$tmp/release-other-fs.log"
kept release-no-hard-links "$url/good2" "cannot link $receipt into $tmp/home-release-no-hard-links/.local/lib/x0ne/v$version (ln: TEST: failed to create hard link: Operation not permitted)" \
    PATH="$tmp/fakeln:$tmp/nogh" FAKE_LN=noperm
# The x0ne renamed into the release's directory is run from there, before any link moves: one
# that does not run where it is (a directory where no program runs, a copy gone wrong: here
# a fake mv that leaves it without x permission) stops the install, which says so, and no
# command is switched to it: those of the version before lead to that version still, and run.
ARGS="--version 0.0.1-test"
run final-run "$url/good"
ARGS=
run final-run "$url/good" PATH="$tmp/fakemv:$tmp/nogh" FAKE_MV=spoil
# shellcheck disable=SC2317 # called through check
final_run_kept() {
    for l in $links; do [ "$(readlink "$dir/$l")" = "../lib/x0ne/v0.0.1-test/$l" ] || return 1; done
    "$dir/x0ne" --version 2>&1 | grep -q OLDER && ! left "$home"
}
check final-run "refused (exit $rc): the x0ne now in v$version does not run there; no link was changed" \
    sh -c "[ '$rc' != 0 ] && grep -qF 'the x0ne now in $ldir/v$version does not run' '$tmp/final-run.log' && grep -qF 'no link was changed' '$tmp/final-run.log' && ! grep -q '^Linked ' '$tmp/final-run.log'"
check final-run "the three commands lead to v0.0.1-test still, and x0ne runs; nothing of the installer's left" final_run_kept
[ "$rc" != 0 ] || sed 's/^/      /' "$tmp/final-run.log"
# The same with real mounts (as root, where unshare allows one). On the release's name, a
# tmpfs, then a directory of the same filesystem that holds a release (a bind mount: the
# device number of ~/.local/lib/x0ne): each refused at the first file, nothing put there,
# what the bound directory held as it was, no command linked. Then ~/.local/lib/x0ne itself
# a bound directory, the work directory and the release's inside it: installed.
if [ "$can_mount" = 1 ]; then
    for k in tmpfs bind; do
        h="$tmp/home-release-$k"
        (umask 022 && mkdir -p "$h/.local/lib/x0ne/v$version" "$h/.local/bin" "$tmp/bound-$k")
        for f in $bins $docs; do echo "PREVIOUS $f" >"$tmp/bound-$k/$f"; done
        rc=0
        # shellcheck disable=SC2016 # the text that sh runs
        in_mount_ns 'k=$1 from=$2 at=$3 seen=$4
            shift 4
            case $k in
                tmpfs) mount -t tmpfs -o mode=0755 none "$at" ;;
                bind) mount --bind "$from" "$at" ;;
            esac
            rc=0
            "$@" || rc=$?
            ls -A "$at" >"$seen"
            exit "$rc"' sh "$k" "$tmp/bound-$k" "$h/.local/lib/x0ne/v$version" "$tmp/release-$k.seen" \
            env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
            sh "$installer" >"$tmp/release-$k.log" 2>&1 || rc=$?
        check "release-$k" "refused (exit $rc) at the first file: no hard link into what is mounted there; no command linked" \
            sh -c "[ '$rc' != 0 ] && grep -qF 'cannot link $receipt into $h/.local/lib/x0ne/v$version (' '$tmp/release-$k.log' && ! grep -q '^Installed ' '$tmp/release-$k.log' && [ ! -e '$h/.local/bin/x0ne' ] && [ ! -L '$h/.local/bin/x0ne' ]"
        [ "$rc" != 0 ] || sed 's/^/      /' "$tmp/release-$k.log"
    done
    check release-tmpfs "nothing was put in the tmpfs, nor in the directory under it" \
        sh -c "[ -f '$tmp/release-tmpfs.seen' ] && [ ! -s '$tmp/release-tmpfs.seen' ] && [ -z \"\$(ls -A '$tmp/home-release-tmpfs/.local/lib/x0ne/v$version')\" ]"
    check release-bind "the eight files of the bound directory are those it held, and nothing else is in it" \
        sh -c "for f in $bins $docs; do [ \"\$(cat '$tmp/bound-bind/'\$f)\" = \"PREVIOUS \$f\" ] || exit 1; done; [ \"\$(ls -A '$tmp/bound-bind' | wc -l | tr -d ' ')\" = 8 ]"
    h="$tmp/home-lib-bind"
    (umask 022 && mkdir -p "$h/.local/lib/x0ne" "$h/.local/bin" "$tmp/bound-lib")
    rc=0
    # shellcheck disable=SC2016 # the text that sh runs
    in_mount_ns 'mount --bind "$1" "$2"; shift 2; exec "$@"' sh "$tmp/bound-lib" "$h/.local/lib/x0ne" \
        env PATH="$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
        sh "$installer" >"$tmp/lib-bind.log" 2>&1 || rc=$?
    check lib-bind "installed (exit $rc) with ~/.local/lib/x0ne a bound directory: the release in it (its eight files, x0ne-proxy, proxy and the receipt), the commands linked, no work directory left" \
        sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$tmp/bound-lib')\" = 'v$version' ] && [ -x '$tmp/bound-lib/v$version/x0ne' ] && [ \"\$(ls -A '$tmp/bound-lib/v$version' | wc -l | tr -d ' ')\" = 11 ] && [ \"\$(readlink '$h/.local/bin/x0ne')\" = ../lib/x0ne/v$version/x0ne ] && [ ! -e '$h/.local/$lockname' ]"
    [ "$rc" = 0 ] || sed 's/^/      /' "$tmp/lib-bind.log"
else
    echo "skip  release-tmpfs, release-bind, lib-bind: no mount can be made here (root, and unshare -rm)"
fi

# ── The signature, the checksum ──────────────────────────────────────────────
try checksum-mismatch refused "checksum MISMATCH for $asset" "$url/bad"
try sums-missing refused "no SHA256SUMS for v$version" "$url/nosums"
try sums-unlisted refused "$asset is not listed in SHA256SUMS" "$url/unlisted"
# The canary goes off when its x0ne-engine runs; in every refusal below, the archive is not
# even downloaded.
try canary installed "Installed $tmp/home-canary/.local/lib/x0ne/v$version" "$url/canary"
check canary "its x0ne-engine ran (x0ne --version) and made the canary" test -e "$tmp/canary"
rm -f "$tmp/canary"
sigfail="signature verification FAILED: SHA256SUMS of v$version is not signed by the release key"
for c in "sig-missing:nosig:no SHA256SUMS.sig for v$version: refusing a release without the maintainer's signature" \
    "sig-not-a-signature:notasig:$sigfail" \
    "sig-sums-replaced:forged:$sigfail" \
    "sig-other-key:otherkey:$sigfail" \
    "sig-other-namespace:othernamespace:$sigfail" \
    "sig-other-release:replay:the signed SHA256SUMS is not the list of v$version: its first line is '# x0ne-Engine v0.0.1-test'" \
    "sig-no-release-line:noline:the signed SHA256SUMS is not the list of v$version"; do
    label=${c%%:*} rest=${c#*:}
    : >"$tmp/requests"
    try "$label" refused "${rest#*:}" "$url/${rest%%:*}"
    check "$label" "the archive was not downloaded, nothing ran" untouched
done
# The key and the check come from the script only: variables of the same names change nothing.
: >"$tmp/requests"
try sig-key-from-environment refused "$sigfail" "$url/otherkey" \
    ALLOWED_SIGNER="dev@x0ne.co namespaces=\"x0ne-engine-release\" ssh-ed25519 $other_key" \
    SIGNER=dev@x0ne.co NAMESPACE=x0ne-engine-release
check sig-key-from-environment "the archive was not downloaded, nothing ran" untouched
: >"$tmp/requests"
try no-ssh-keygen refused "ssh-keygen is required, in /usr/sbin, /usr/bin, /sbin or /bin" "$url/good" PATH="$tmp/nossh"
try ssh-keygen-8.0 refused "this ssh-keygen cannot verify signatures (no 'ssh-keygen -Y verify')" "$url/good" PATH="$tmp/oldssh:$tmp/nossh"
check ssh-keygen "no request reached the server" test ! -s "$tmp/requests"
: >"$tmp/requests"
try cpu-aarch64 refused "unsupported platform: Linux aarch64" "$url/good" PATH="$tmp/uname:$tmp/nogh" FAKE_UNAME_M=aarch64
try os-darwin refused "unsupported platform: Darwin arm64" "$url/good" PATH="$tmp/uname:$tmp/nogh" FAKE_UNAME_S=Darwin FAKE_UNAME_M=arm64
# A uname that prints Linux and x86_64, then fails: its words are not taken for an answer.
try uname-fails refused "the platform could not be read (uname)" "$url/good" PATH="$tmp/uname:$tmp/nogh" FAKE_UNAME_RC=3
check unsupported "no request reached the server" test ! -s "$tmp/requests"

# ── The downloads ────────────────────────────────────────────────────────────
: >"$tmp/requests"
try http-mirror refused "X0NE_ENGINE_RELEASES_URL is $http_url/good: a mirror is reached over https only" "$http_url/good"
check http-mirror "no request reached either server" test ! -s "$tmp/requests"
try https-redirected-to-http refused "download of SHA256SUMS failed: a URL or a redirect that is not https (curl exit 1)" "$url/redirect/good"
try without-curl refused "curl is required" "$url/good" PATH="$tmp/nocurl"
# timeout bounds each download from outside curl, with --foreground (so that an interrupt
# reaches curl): one without that option, as busybox's, never starts curl: refused, no request.
mkdir "$tmp/oldtimeout"
# shellcheck disable=SC2016 # the fake's own text
printf '#!/bin/sh\n# TEST fake timeout without --foreground.\ncase "$1" in --foreground) echo "timeout: unrecognized option: foreground" >&2; exit 125 ;; esac\nexec "%s" "$@"\n' "$(command -v timeout)" >"$tmp/oldtimeout/timeout"
chmod 0755 "$tmp/oldtimeout/timeout"
: >"$tmp/requests"
try timeout-no-foreground refused "download of SHA256SUMS failed: curl exit 125" "$url/good" PATH="$tmp/oldtimeout:$tmp/nogh"
check timeout-no-foreground "no request reached the server" test ! -s "$tmp/requests"
# One transfer per download: curl expands no pattern in the URL (--globoff). A mirror URL
# with {,} is asked for as it is, once (404), where curl would ask for it twice.
: >"$tmp/requests"
try url-pattern refused "no SHA256SUMS for v$version: this release is not published" "$url/good{,}"
check url-pattern "one request, for the path as given" test "$(grep -c . "$tmp/requests")" = 1
# curl reads no configuration file (-q): a .curlrc in CURL_HOME, and in HOME, that would
# write a trace of each transfer, is ignored. The control shows that curl reads it otherwise.
mkdir -p "$tmp/curlhome"
mkdir -m 0755 "$tmp/home-curlrc"
printf 'trace-ascii = "%s"\n' "$tmp/curlrc-trace" >"$tmp/curlhome/.curlrc"
cp "$tmp/curlhome/.curlrc" "$tmp/home-curlrc/.curlrc"
CURL_HOME="$tmp/curlhome" curl -fsS --cacert "$tmp/cert.pem" -o /dev/null "$url/good/download/v$version/SHA256SUMS"
if [ -s "$tmp/curlrc-trace" ]; then
    ok "control: curl without -q reads the .curlrc of CURL_HOME (a trace was written)"
else
    ko "control: curl did not read the .curlrc of CURL_HOME"
fi
rm -f "$tmp/curlrc-trace"
try curlrc installed "Linked $tmp/home-curlrc/.local/bin/x0ne -> " "$url/good" CURL_HOME="$tmp/curlhome"
check curlrc "no trace written: no .curlrc was read" test ! -e "$tmp/curlrc-trace"

# The caps, checked before anything reads a download, and downloads cut short. Each refusal
# says what happened, never a bare "HTTP status 200".
for want in "MAX_LIST_BYTES=$cap_list" "MAX_ARCHIVE_BYTES=$cap_archive"; do
    if grep -qx -e "$want" "$installer"; then ok "install.sh: $want"; else ko "install.sh: no line $want"; fi
done
if [ "$real" = 1 ]; then
    size=$(wc -c <"$goodrel/$asset" | tr -d ' ')
    check default "the release archive, $size bytes, is under the cap of $cap_archive" test "$size" -le "$cap_archive"
fi
: >"$tmp/requests"
try cap-sums refused "download of SHA256SUMS failed: larger than the cap of $cap_list bytes (curl exit 63)" "$url/bigsums"
check cap-sums "only SHA256SUMS was requested" test "$(cat "$tmp/requests")" = "https /bigsums/download/v$version/SHA256SUMS"
try cap-sums-at installed "Linked $tmp/home-cap-sums-at/.local/bin/x0ne -> " "$url/atcap"
# Without the cap in curl (before 8.4.0, a size not announced): what curl receives goes
# through head -c, which lets one byte past the cap through and closes.
: >"$tmp/requests"
try cap-sums-old-curl refused "download of SHA256SUMS failed: larger than the cap of $cap_list bytes: stopped one byte past it" "$url/bigsums" PATH="$tmp/oldcurl:$tmp/nogh"
check cap-sums-old-curl "only SHA256SUMS was requested" test "$(cat "$tmp/requests")" = "https /bigsums/download/v$version/SHA256SUMS"
try cap-sums-at-old-curl installed "Linked $tmp/home-cap-sums-at-old-curl/.local/bin/x0ne -> " "$url/atcap" PATH="$tmp/oldcurl:$tmp/nogh"
: >"$tmp/requests"
try cap-sig refused "download of SHA256SUMS.sig failed: larger than the cap of $cap_list bytes (curl exit 63)" "$url/bigsig"
check cap-sig "the archive was not requested" sh -c "! grep -qF '/$asset' '$tmp/requests'"
try cap-archive refused "download of $asset failed: larger than the cap of $cap_archive bytes (curl exit 63)" "$url/bigarchive"
# An answer of no announced size and no end (the server stops $endless_extra bytes past the
# cap when no one stops it). Whatever curl's version, no file on the disk passes the cap by
# more than one byte, and the refusal names the cap, not a failure of the network or of the
# disk. Each case runs under a file size limit of the system, the cap rounded up to a block
# of 512 bytes: a download written past it fails there, as a write refused. A fake wc notes
# the size the file had when the installer read it.
rc=0
# shellcheck disable=SC2016 # the text that sh runs
FAKE_FSIZE_BLOCKS=129 "$tmp/fsize/sh" -c 'head -c 66049 /dev/zero >"$1"' sh "$tmp/fsize.ctl" 2>/dev/null || rc=$?
fsize_ctl=$(wc -c <"$tmp/fsize.ctl" | tr -d ' ')
if [ "$rc" != 0 ] && [ "$fsize_ctl" = 66048 ]; then
    ok "control: under a limit of 129 blocks a file stops at 66048 bytes, and the write past it fails"
else
    ko "control: under a limit of 129 blocks, head -c 66049 exited $rc and left $fsize_ctl bytes, expected a failure and 66048"
fi
# endless <label> <site> <file> <cap> <curl|head> [VAR=value ...]: refused, the cap named.
# curl: by curl's own cap (exit 63), the file never past the cap. head: by head -c, the
# file of the cap plus one byte when its size was read.
endless() {
    e_label=$1 e_file=$3 e_cap=$4 e_by=$5
    e_site=$2
    shift 5
    : >"$tmp/requests"
    rm -f "$tmp/$e_label.wc"
    SH="$tmp/fsize/sh"
    if [ "$e_by" = curl ]; then
        e_line="download of $e_file failed: larger than the cap of $e_cap bytes (curl exit 63)"
    else
        e_line="download of $e_file failed: larger than the cap of $e_cap bytes: stopped one byte past it"
    fi
    try "$e_label" refused "$e_line" "$url/$e_site" FAKE_FSIZE_BLOCKS=$((e_cap / 512 + 1)) FAKE_WC_LOG="$tmp/$e_label.wc" "$@"
    SH='sh'
    e_size=$(tail -n 1 "$tmp/$e_label.wc" 2>/dev/null || true)
    if [ "$e_by" = curl ]; then
        check "$e_label" "the file held ${e_size:-0} bytes when its size was read, the cap of $e_cap at most" \
            test "${e_size:-0}" -le "$e_cap"
    else
        check "$e_label" "the file held ${e_size:-0} bytes when its size was read: the cap of $e_cap and one byte, no more" \
            test "${e_size:-0}" = "$((e_cap + 1))"
    fi
    check "$e_label" "no bare \"HTTP status 200\"" sh -c "! grep -qF '(HTTP status 200)' '$tmp/$e_label.log'"
}
W="PATH=$tmp/wclog:$tmp/nogh"
WO="PATH=$tmp/wclog:$tmp/oldcurl:$tmp/nogh"
by='head'
[ "$curl_stops" = 0 ] || by='curl'
endless endless-sums endless-sums SHA256SUMS "$cap_list" "$by" "$W"
check endless-sums "only SHA256SUMS was requested" test "$(cat "$tmp/requests")" = "https /endless-sums/download/v$version/SHA256SUMS"
endless endless-sums-old-curl endless-sums SHA256SUMS "$cap_list" head "$WO"
check endless-sums-old-curl "only SHA256SUMS was requested" test "$(cat "$tmp/requests")" = "https /endless-sums/download/v$version/SHA256SUMS"
endless endless-sig-old-curl endless-sig SHA256SUMS.sig "$cap_list" head "$WO"
check endless-sig-old-curl "the archive was not requested" sh -c "! grep -qF '/$asset' '$tmp/requests'"
endless endless-archive-old-curl endless-archive "$asset" "$cap_archive" head "$WO"
# A size that cannot be read is not a size under the cap.
try size-unreadable refused "download of SHA256SUMS failed: the size of what was received could not be read" "$url/good" "$W" FAKE_WC_SAY=many
# head -c is what bounds a download: a head without -c, or one that fails, leaves no
# download, and the install stops there.
try head-without-c refused "download of SHA256SUMS failed: what was received could not be written" "$url/good" PATH="$tmp/headfake:$tmp/nogh" FAKE_HEAD=noc
try head-fails refused "download of SHA256SUMS failed: what was received could not be written" "$url/good" PATH="$tmp/headfake:$tmp/nogh" FAKE_HEAD=fails
# curl writes what it receives to /dev/fd/3, the pipe that head reads. Where that name
# cannot be opened (no /dev/fd; here a copy of the installer that names another path):
# refused, nothing installed.
if [ "$(grep -c -e '--output /dev/fd/3 ' "$installer")" = 1 ]; then
    sed 's|--output /dev/fd/3 |--output /nonexistent/fd/3 |' "$installer" >"$tmp/install-nofd.sh"
    kept_installer=$installer
    installer=$tmp/install-nofd.sh
    try no-dev-fd refused "download of SHA256SUMS failed: " "$url/good"
    installer=$kept_installer
else
    ko "install.sh: not one curl --output /dev/fd/3"
fi
# Cut, the connection closed without the end of TLS: curl 56 with OpenSSL 3.5 (Debian 13),
# 18 with OpenSSL 3.0 (Ubuntu 24.04), which reads that end as a clean one; after the end
# of TLS, 18 everywhere. Each is said as it happened.
cut_said='(the connection broke during the transfer \(curl exit 56|the transfer ended before the size the server announced \(curl exit 18), after HTTP status 200\)'
try cut-sums refused "download of SHA256SUMS failed: the " "$url/cut"
check cut-sums "said as curl saw it" grep -qE "download of SHA256SUMS failed: $cut_said" "$tmp/cut-sums.log"
try cut-archive refused "download of $asset failed: the " "$url/cutasset"
check cut-archive "said as curl saw it" grep -qE "download of $asset failed: $cut_said" "$tmp/cut-archive.log"
try cut-clean refused "download of SHA256SUMS failed: the transfer ended before the size the server announced (curl exit 18, after HTTP status 200)" "$url/cutclean"
for c in cap-sums cap-sums-old-curl cap-sig cap-archive cut-sums cut-archive cut-clean; do
    check "$c" "no bare \"HTTP status 200\"" sh -c "! grep -qF '(HTTP status 200)' '$tmp/$c.log'"
done

# The time a download may take: curl gives up on a transfer that brings less than
# STALL_BYTES a second for STALL_SECONDS, or that lasts more than MAX_LIST_SECONDS
# (SHA256SUMS, its signature) or MAX_ARCHIVE_SECONDS (the archive); timeout stops curl
# GRACE_SECONDS later if curl has not stopped by itself, and kills it GRACE_SECONDS after.
for want in STALL_BYTES=1000 STALL_SECONDS=60 MAX_LIST_SECONDS=120 MAX_ARCHIVE_SECONDS=3600 GRACE_SECONDS=10; do
    if [ "$(grep -cx -e "$want" "$installer")" = 1 ]; then ok "install.sh: $want"; else ko "install.sh: not one line $want"; fi
done
# The cases run a copy of the installer whose limits are seconds, not minutes, and that
# differs by those four lines alone: a stall after 3 seconds (curl averages the speed over
# some 5 seconds, which add to them once bytes came), SHA256SUMS and its signature within
# 16, the archive within 18, timeout 3 seconds later, and kill 3 seconds after. The server
# holds each connection $stall_hold seconds when no one closes it: an installer without a
# limit ends only then. A stall before the cap (no connection, no answer, half the archive)
# must end within 11 seconds, well before the time limit of the file: a stall seen by the
# time limit alone, as without --speed-limit or --connect-timeout, ends at 16 or 18.
sed -e 's/^STALL_SECONDS=60$/STALL_SECONDS=3/' -e 's/^MAX_LIST_SECONDS=120$/MAX_LIST_SECONDS=16/' \
    -e 's/^MAX_ARCHIVE_SECONDS=3600$/MAX_ARCHIVE_SECONDS=18/' -e 's/^GRACE_SECONDS=10$/GRACE_SECONDS=3/' "$installer" >"$tmp/install-quick.sh"
check stalls "the copy with short limits differs from install.sh by four lines" \
    test "$(awk 'NR == FNR { a[FNR] = $0; next } a[FNR] != $0 { d++ } END { print d + 0 }' "$installer" "$tmp/install-quick.sh")" = 4
# A fake curl that answers nothing and keeps no time limit: timeout stops it. Another that
# also ignores SIGTERM: timeout kills it.
mkdir "$tmp/hangcurl" "$tmp/deafcurl"
printf '#!/bin/sh\n# TEST fake curl: answers nothing, keeps no time limit.\nexec sleep 40\n' >"$tmp/hangcurl/curl"
printf '#!/bin/sh\n# TEST fake curl: answers nothing, keeps no time limit, ignores SIGTERM.\ntrap "" TERM\nexec sleep 40\n' >"$tmp/deafcurl/curl"
chmod 0755 "$tmp/hangcurl/curl" "$tmp/deafcurl/curl"
# stall_start <label> <releases URL> [VAR=value ...]: that copy against that URL, in the
# background; its exit status and the seconds it took go to $tmp/<label>.took.
stall_pids=
stall_start() {
    ss_label=$1 ss_site=$2
    shift 2
    (
        ss_rc=0
        mkdir -m 0755 "$tmp/home-$ss_label"
        ss_t0=$(date +%s)
        env PATH="$tmp/nogh" HOME="$tmp/home-$ss_label" X0NE_ENGINE_RELEASES_URL="$ss_site" \
            CURL_CA_BUNDLE="$tmp/cert.pem" "$@" sh "$tmp/install-quick.sh" >"$tmp/$ss_label.log" 2>&1 || ss_rc=$?
        echo "$ss_rc $(($(date +%s) - ss_t0))" >"$tmp/$ss_label.took"
    ) &
    stall_pids="$stall_pids $!"
}
# stall_ended <label> <line> [<seconds>]: refused with <line>, nothing installed, within
# <seconds> (28 by default: before the server let go of the connection).
stall_ended() {
    se_rc=none se_took=999 se_max=${3:-28}
    [ ! -s "$tmp/$1.took" ] || read -r se_rc se_took <"$tmp/$1.took"
    if [ "$se_rc" != 0 ] && [ "$se_rc" != none ] && grep -qF -e "$2" "$tmp/$1.log" && [ "$se_took" -le "$se_max" ] &&
        [ ! -e "$tmp/home-$1/.local/bin/x0ne-engine" ] && ! left "$tmp/home-$1"; then
        ok "$1: refused (exit $se_rc) after $se_took s, nothing installed: $(grep -F -e "$2" "$tmp/$1.log" | head -n 1 | cut -c1-200)"
    else
        ko "$1: exit $se_rc after $se_took s, expected a refusal within $se_max s with \"$2\""
        sed 's/^/      /' "$tmp/$1.log"
    fi
}
stall_start stall-connect "$mute_url/good"
stall_start stall-sums "$url/silent-sums"
stall_start stall-sig "$url/silent-sig"
stall_start stall-archive "$url/half-archive"
stall_start stall-past-cap "$url/pastcap-sums"
stall_start stall-past-cap-old-curl "$url/pastcap-sums" PATH="$tmp/oldcurl:$tmp/nogh"
stall_start slow-sums "$url/slow-sums"
stall_start slow-sig "$url/slow-sig"
stall_start slow-archive "$url/slow-archive"
stall_start curl-hangs "$url/good" PATH="$tmp/hangcurl:$tmp/nogh"
stall_start curl-deaf "$url/good" PATH="$tmp/deafcurl:$tmp/nogh"
# shellcheck disable=SC2086 # the list of process ids
wait $stall_pids
stalled="the transfer stalled (less than 1000 bytes a second for 3 seconds, or no connection in that time), or lasted more than the"
# A connection that never becomes one (no TLS answer): the same sentence, after the same time.
stall_ended stall-connect "download of SHA256SUMS failed: $stalled 16 seconds it may take (curl exit 28, after HTTP status 000). Nothing was installed." 11
# No answer at all, to the first request and to the second.
stall_ended stall-sums "download of SHA256SUMS failed: $stalled 16 seconds it may take (curl exit 28, after HTTP status 000). Nothing was installed." 11
stall_ended stall-sig "download of SHA256SUMS.sig failed: $stalled 16 seconds it may take (curl exit 28, after HTTP status 000). Nothing was installed." 11
# Half of the archive, then nothing.
stall_ended stall-archive "download of $asset failed: $stalled 18 seconds it may take (curl exit 28, after HTTP status 200). Nothing was installed." 11
# The cap and one byte, then nothing. A curl that stops at the cap by itself (8.4.0) never
# waits; one that does not is stopped as stalled, and the refusal names the cap.
if [ "$curl_stops" = 1 ]; then
    stall_ended stall-past-cap "download of SHA256SUMS failed: larger than the cap of $cap_list bytes (curl exit 63)"
else
    stall_ended stall-past-cap "download of SHA256SUMS failed: larger than the cap of $cap_list bytes: stopped one byte past it, refused before any use (curl exit 28)"
fi
stall_ended stall-past-cap-old-curl "download of SHA256SUMS failed: larger than the cap of $cap_list bytes: stopped one byte past it, refused before any use (curl exit 28)"
# Bytes that keep coming, faster than a stall, under the cap: stopped at the time limit of
# the file.
stall_ended slow-sums "download of SHA256SUMS failed: $stalled 16 seconds it may take (curl exit 28, after HTTP status 200). Nothing was installed."
stall_ended slow-sig "download of SHA256SUMS.sig failed: $stalled 16 seconds it may take (curl exit 28, after HTTP status 200). Nothing was installed."
stall_ended slow-archive "download of $asset failed: $stalled 18 seconds it may take (curl exit 28, after HTTP status 200). Nothing was installed."
# A curl that keeps no time limit: timeout stops it 3 seconds past the limit of the file; one
# that ignores SIGTERM too, timeout kills it 3 seconds later.
stall_ended curl-hangs "download of SHA256SUMS failed: curl did not stop within 19 seconds, and timeout stopped it (exit 124). Nothing was installed."
stall_ended curl-deaf "download of SHA256SUMS failed: curl did not stop within 19 seconds, and timeout stopped it (exit 137). Nothing was installed."

# ── HOME and the directories under it ────────────────────────────────────────
# HOME is resolved once, as the system resolves it. Each directory from / down to it must be
# root's or yours, searchable, with no w for its group or for others in its mode (root's
# sticky ones excepted); HOME itself yours, with none. ~/.local, ~/.local/lib,
# ~/.local/lib/x0ne and ~/.local/bin must be yours, and directories: such a w there is
# removed (chmod go-w), which the installer says. Refused before any request, the directory
# and the fix named; nothing made in a directory that does not pass.
: >"$tmp/requests"
try home-relative refused "HOME (relative/home) is not an absolute path" "$url/good" HOME=relative/home
try home-missing refused "HOME ($tmp/no-such-home) is not a directory you can enter" "$url/good" HOME="$tmp/no-such-home"
check home "no request reached the server" test ! -s "$tmp/requests"
# HOME through a link: the install goes under the directory it leads to, named by that
# path. Through a link whose target goes up (..): the physical parent.
mkdir -m 0755 "$tmp/home-real" "$tmp/home-real-dotdot"
ln -s home-real "$tmp/home-via-link"
run home-link "$url/good" HOME="$tmp/home-via-link"
check home-link "installed (exit $rc) under $tmp/home-real, named so" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Linked $tmp/home-real/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne' '$tmp/home-link.log' && [ -f '$tmp/home-real/.local/lib/x0ne/v$version/x0ne' ]"
ln -s "$tmp/home-real/../home-real-dotdot" "$tmp/home-via-dotdot"
run home-link-dotdot "$url/good" HOME="$tmp/home-via-dotdot"
check home-link-dotdot "installed (exit $rc) under $tmp/home-real-dotdot, named so" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Linked $tmp/home-real-dotdot/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne' '$tmp/home-link-dotdot.log'"
# refused_at <label> <directory named> <line> [VAR=value ...]: run, refused before any
# request with <line>, which names that directory.
refused_at() {
    ra_label=$1 ra_line=$3
    shift 3
    : >"$tmp/requests"
    run "$ra_label" "$url/good" "$@"
    if [ "$rc" != 0 ] && grep -qF -e "$ra_line" "$tmp/$ra_label.log" && [ ! -s "$tmp/requests" ]; then
        ok "$ra_label: refused (exit $rc) before any request: $(grep -F -e "$ra_line" "$tmp/$ra_label.log" | head -n 1 | cut -c1-150)"
    else
        ko "$ra_label: exit $rc, expected a refusal before any request with \"$ra_line\""
        sed 's/^/      /' "$tmp/$ra_label.log"
    fi
}
theirs="a directory above HOME must be root's or yours, HOME and those under it yours (uid $me)"
open="another account could change what is installed there"
shared="if it is not meant to be shared; otherwise install elsewhere, with the Debian package (docs/install.md). Nothing was installed."
# HOME not yours (as root, every directory made here is): refused. A HOME whose name ends
# with a dot: installed there.
if [ "$me" != 0 ]; then
    refused_at home-not-yours /usr "/usr belongs to uid 0: $theirs" HOME=/usr
fi
try dot. installed "Linked $tmp/home-dot./.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
# A link on the way to HOME whose target ends with a line feed, which $(...) would drop:
# the path it leads to is kept as it is.
lfdir=$(printf '%s/home-lf\n.' "$tmp")
lfdir=${lfdir%.}
mkdir -m 0755 "$lfdir"
ln -s "${lfdir##*/}" "$tmp/home-via-lf"
run home-link-lf "$url/good" HOME="$tmp/home-via-lf"
check home-link-lf "installed (exit $rc) under $tmp/home-lf and a line feed" \
    sh -c "[ '$rc' = 0 ] && [ -L '$lfdir/.local/bin/x0ne' ] && [ -f '$lfdir/.local/lib/x0ne/v$version/x0ne' ]"
# HOME's path, as given, through a link in a directory others can write, or met inside the
# target of another link: resolved by the system as any other, once. The install goes under
# the directory the link led to then, whose own path passes, and names it by that path; the
# link is not read again, and nothing is made beside it. (Who can change such a link says
# where HOME is for every program of that account: no installer changes that.)
mkdir -m 0777 "$tmp/open-link" "$tmp/open-nested"
mkdir -m 0755 "$tmp/home-real-ol" "$tmp/home-real-nested"
ln -s "$tmp/home-real-ol" "$tmp/open-link/h"
run home-link-open "$url/good" HOME="$tmp/open-link/h"
check home-link-open "installed (exit $rc) under $tmp/home-real-ol, named so; nothing made beside the link" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Linked $tmp/home-real-ol/.local/bin/x0ne -> ' '$tmp/home-link-open.log' && [ \"\$(ls -A '$tmp/open-link')\" = h ]"
ln -s "$tmp/home-real-nested" "$tmp/open-nested/h"
ln -s open-nested/h "$tmp/home-via-nested"
run home-link-nested "$url/good" HOME="$tmp/home-via-nested"
check home-link-nested "installed (exit $rc) under $tmp/home-real-nested, named so; nothing made beside the link" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Linked $tmp/home-real-nested/.local/bin/x0ne -> ' '$tmp/home-link-nested.log' && [ \"\$(ls -A '$tmp/open-nested')\" = h ]"
# HOME named through /proc/self/fd/<n>, a link only the system can follow (its text, read by
# another process, names that process): resolved, the install under the directory it is.
mkdir -m 0755 "$tmp/home-proc-fd"
rc=0
env PATH="$tmp/nogh" HOME=/proc/self/fd/9 X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
    sh "$installer" 9<"$tmp/home-proc-fd" >"$tmp/home-proc-fd.log" 2>&1 || rc=$?
check home-proc-fd "installed (exit $rc) under $tmp/home-proc-fd, named so" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Linked $tmp/home-proc-fd/.local/bin/x0ne -> ' '$tmp/home-proc-fd.log' && [ -f '$tmp/home-proc-fd/.local/lib/x0ne/v$version/x0ne' ]"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/home-proc-fd.log"
# A backslash in HOME's path (GNU sha256sum marks such a name in what it prints): installed.
mkdir -m 0755 "$tmp/back\\slash"
run home-backslash "$url/good" HOME="$tmp/back\\slash"
check home-backslash "installed (exit $rc) under $tmp/back\\slash" \
    sh -c "[ '$rc' = 0 ] && [ -L '$tmp/back\\slash/.local/bin/x0ne' ] && [ -f '$tmp/back\\slash/.local/lib/x0ne/v$version/x0ne' ]"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/home-backslash.log"
# Above HOME: a directory its group or others can write, sticky or not, unless it is root's
# and sticky: refused, the chmod to run named, the directory not changed. Writable by its
# group: refused whoever is in that group (no member is counted: an account taken out of a
# group keeps it in the sessions it has open).
(umask 022 && mkdir -p "$tmp/open/home" "$tmp/sticky/home" "$tmp/groupw/home" "$tmp/otherw/home")
chmod 0777 "$tmp/open"
chmod 1777 "$tmp/sticky"
chmod 0775 "$tmp/groupw"
chmod 0757 "$tmp/otherw"
refused_at above-open "$tmp/open" "$tmp/open is writable by its group or by others (drwxrwxrwx): $open. Fix: chmod go-w '$tmp/open' $shared" HOME="$tmp/open/home"
check above-open "nothing made in HOME" test -z "$(ls -A "$tmp/open/home")"
refused_at above-group "$tmp/groupw" "$tmp/groupw is writable by its group or by others (drwxrwxr-x): $open. Fix: chmod go-w '$tmp/groupw' $shared" HOME="$tmp/groupw/home"
check above-group "nothing made in HOME; the directory still $(mode "$tmp/groupw")" \
    sh -c "[ -z \"\$(ls -A '$tmp/groupw/home')\" ] && [ '$(mode "$tmp/groupw")' = drwxrwxr-x ]"
# Writable by others and not by its group: refused alike.
refused_at above-others "$tmp/otherw" "$tmp/otherw is writable by its group or by others (drwxr-xrwx): $open. Fix: chmod go-w '$tmp/otherw' $shared" HOME="$tmp/otherw/home"
if [ "$me" != 0 ]; then
    refused_at above-sticky-yours "$tmp/sticky" "$tmp/sticky is writable by its group or by others (drwxrwxrwt)" HOME="$tmp/sticky/home"
else
    # root's and sticky, as /tmp: no other account can rename or remove what is root's there.
    run above-sticky-root "$url/good" HOME="$tmp/sticky/home"
    check above-sticky-root "installed (exit $rc) under a sticky directory of root's" test -L "$tmp/sticky/home/.local/bin/x0ne"
fi
# HOME itself: no w for its group or for others, sticky or not, root's too (as root, every
# directory made here is root's: the exception is for the directories above HOME).
mkdir -m 0775 "$tmp/home-home-group"
refused_at home-group "$tmp/home-home-group" "$tmp/home-home-group is writable by its group or by others (drwxrwxr-x): $open. Fix: chmod go-w '$tmp/home-home-group' $shared"
check home-group "nothing made in it; still $(mode "$tmp/home-home-group")" \
    sh -c "[ -z \"\$(ls -A '$tmp/home-home-group')\" ] && [ '$(mode "$tmp/home-home-group")' = drwxrwxr-x ]"
mkdir -m 1777 "$tmp/home-home-sticky"
refused_at home-sticky "$tmp/home-home-sticky" "$tmp/home-home-sticky is writable by its group or by others (drwxrwxrwt)"
# The command a refusal gives is one a shell reads back as it is, whatever the path holds: a
# HOME whose name has a space and a quote, writable by its group: the chmod printed, run by
# sh, makes it pass. As an ordinary user, the same for a ~/.local that cannot be searched.
qhome="$tmp/Jean Dupont's home"
mkdir -m 0775 "$qhome"
run fix-quoted "$url/good" HOME="$qhome"
fix_cmd=$(sed -n 's/.* Fix: \(chmod go-w .*\) if it is not meant to be shared; otherwise .*/\1/p' "$tmp/fix-quoted.log")
# shellcheck disable=SC2016 # the text that sh runs
check fix-quoted "refused (exit $rc); the chmod it prints, read by a shell, takes the write permission from that HOME: $fix_cmd" \
    sh -c '[ "$1" != 0 ] && [ -n "$2" ] && sh -c "$2" && [ "$(ls -ld "$3" | cut -c1-10)" = drwxr-xr-x ]' sh "$rc" "$fix_cmd" "$qhome"
if [ "$me" != 0 ]; then
    chmod 0755 "$qhome" 2>/dev/null || true
    mkdir -m 0600 "$qhome/.local"
    run fix-quoted "$url/good" HOME="$qhome"
    fix_cmd=$(sed -n 's/.* Fix: \(chmod u+x .*\)\. Nothing was installed\.$/\1/p' "$tmp/fix-quoted.log")
    # shellcheck disable=SC2016 # the text that sh runs
    check fix-quoted "refused (exit $rc) at ~/.local, which cannot be searched; the chmod it prints, read by a shell, makes it searchable: $fix_cmd" \
        sh -c '[ "$1" != 0 ] && [ -n "$2" ] && sh -c "$2" && [ -x "$3/.local" ]' sh "$rc" "$fix_cmd" "$qhome"
fi
# under <label> <path under HOME> <mode>: HOME=$tmp/home-<label>, that path made in it (each
# directory 0755), then given that mode.
under() {
    (umask 022 && mkdir -p "$tmp/home-$1/$2")
    chmod "$3" "$tmp/home-$1/$2"
}
# The four directories the install uses. One of yours that its group or others can write
# (0775, as a umask of 002 makes it; 0777; sticky or not) is given chmod go-w, which the
# installer says in one line, then used.
# fixed <label> <path under HOME> <mode it had> <mode it has then>: installed, that said.
fixed() {
    try "$1" installed "Removed the write permission of group and others on $tmp/home-$1/$2 (chmod go-w; it was $3" "$url/good"
    check "$1" "$2 is $(mode "$tmp/home-$1/$2") now" test "$(mode "$tmp/home-$1/$2")" = "$4"
}
for c in .local:local .local/lib:lib .local/lib/x0ne:x0ne .local/bin:bin; do
    under "${c#*:}-open" "${c%%:*}" 0777
    fixed "${c#*:}-open" "${c%%:*}" drwxrwxrwx drwxr-xr-x
    under "${c#*:}-group" "${c%%:*}" 0775
    fixed "${c#*:}-group" "${c%%:*}" drwxrwxr-x drwxr-xr-x
done
under bin-sticky .local/bin 1777
fixed bin-sticky .local/bin drwxrwxrwt drwxr-xr-t
under bin-others .local/bin 0757
fixed bin-others .local/bin drwxr-xrwx drwxr-xr-x
# An access ACL that lets another account write (set as an extended attribute by python3:
# these images have no setfacl). The group bits of the mode are its mask: the same chmod
# takes the w from every entry under it. Installed; the entry is there, the mask without w.
under bin-acl .local/bin 0755
# shellcheck disable=SC2317 # called through check
acl_closed() {
    python3 -I -c '
import os, struct, sys
b = os.getxattr(sys.argv[1], "system.posix_acl_access")
e = [struct.unpack("<HHI", b[i:i + 8]) for i in range(4, len(b), 8)]
# The named user (0x02) is still listed; neither the mask (0x10) nor others (0x20) have w (2).
sys.exit(0 if any(t == 0x02 for t, p, q in e) and not any(p & 2 for t, p, q in e if t in (0x10, 0x20)) else 1)' "$1"
}
if python3 -I -c '
import os, struct, sys
# user::rwx, user:4243:rwx, group::r-x, mask::rwx, other::r-x (POSIX ACL, version 2)
e = [(0x01, 7, 0xffffffff), (0x02, 7, 4243), (0x04, 5, 0xffffffff), (0x10, 7, 0xffffffff), (0x20, 5, 0xffffffff)]
os.setxattr(sys.argv[1], "system.posix_acl_access", struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *x) for x in e))' "$tmp/home-bin-acl/.local/bin" 2>/dev/null; then
    check bin-acl "control: with that ACL the mode shows $(mode "$tmp/home-bin-acl/.local/bin"), its mask" test "$(mode "$tmp/home-bin-acl/.local/bin")" = drwxrwxr-x
    fixed bin-acl .local/bin drwxrwxr-x drwxr-xr-x
    check bin-acl "the account the ACL names is still listed, under a mask that has no w left" acl_closed "$tmp/home-bin-acl/.local/bin"
else
    echo "skip  bin-acl: no access ACL can be set here"
fi
# One of the four that is not yours (a mount made with uid=: here a fake ls): refused
# whatever its mode, which is not changed.
under bin-foreign .local/bin 0777
refused_at bin-foreign .local/bin "$tmp/home-bin-foreign/.local/bin belongs to uid 4242: $theirs" \
    PATH="$tmp/uidls:$tmp/nogh" FAKE_LS_FOREIGN="$tmp/home-bin-foreign/.local/bin"
check bin-foreign "its mode not changed" test "$(mode "$tmp/home-bin-foreign/.local/bin")" = drwxrwxrwx
# One that chmod does not change (a mount that keeps no mode: here a fake chmod): refused,
# nothing made in it.
under local-deaf .local 0777
refused_at local-deaf .local "$tmp/home-local-deaf/.local is writable by its group or by others (drwxrwxrwx), and chmod go-w did not change that" \
    PATH="$tmp/keepchmod:$tmp/nogh" FAKE_CHMOD_DEAF="$tmp/home-local-deaf/.local"
check local-deaf "nothing made in it" test -z "$(ls -A "$tmp/home-local-deaf/.local")"
# A link of yours where a directory goes, to a directory of yours: refused, nothing made where
# it leads. A file there: refused.
mkdir -m 0755 "$tmp/elsewhere"
for c in .local:local-link .local/lib/x0ne:x0ne-link .local/bin:bin-link; do
    p=${c%%:*} l=${c#*:}
    case $p in
        */*) (umask 022 && mkdir -p "$tmp/home-$l/${p%/*}") ;;
        *) mkdir -m 0755 "$tmp/home-$l" ;;
    esac
    ln -s "$tmp/elsewhere" "$tmp/home-$l/$p"
    refused_at "$l" "$p" "$tmp/home-$l/$p is a link: the install uses the directories themselves, never what a link leads to"
done
check links "nothing made where the links lead" test -z "$(ls -A "$tmp/elsewhere")"
(umask 022 && mkdir -p "$tmp/home-bin-file/.local")
: >"$tmp/home-bin-file/.local/bin"
refused_at bin-file .local/bin "$tmp/home-bin-file/.local/bin is not a directory"
# As root: a directory above HOME of another account, a HOME of another account, a ~/.local
# of another account.
if [ "$me" = 0 ]; then
    (umask 022 && mkdir -p "$tmp/foreign/home" "$tmp/home-foreign-home" "$tmp/home-local-foreign/.local")
    chown 4242 "$tmp/foreign" "$tmp/home-foreign-home" "$tmp/home-local-foreign/.local"
    refused_at above-foreign "$tmp/foreign" "$tmp/foreign belongs to uid 4242: $theirs" HOME="$tmp/foreign/home"
    refused_at home-foreign "$tmp/home-foreign-home" "$tmp/home-foreign-home belongs to uid 4242: $theirs" HOME="$tmp/home-foreign-home"
    refused_at local-foreign .local "$tmp/home-local-foreign/.local belongs to uid 4242: $theirs"
else
    echo "skip  above-foreign, home-foreign, local-foreign: chown needs root"
fi
# As an ordinary user (root searches and reads every directory): one that cannot be searched
# is refused, as a missing one would not be; ~/.local/bin that cannot be read is used all the
# same (nothing lists it: the commands go by their names); ~/.local/lib/x0ne, whose
# directories are listed, is refused.
if [ "$me" != 0 ]; then
    under local-unsearchable .local 0600
    refused_at local-unsearchable .local "$tmp/home-local-unsearchable/.local cannot be searched (no x permission for you)"
    chmod 0755 "$tmp/home-local-unsearchable/.local"
    under bin-unreadable .local/bin 0300
    try bin-unreadable installed "Linked $tmp/home-bin-unreadable/.local/bin/x0ne -> " "$url/good"
    chmod 0755 "$tmp/home-bin-unreadable/.local/bin"
    under x0ne-unreadable .local/lib/x0ne 0300
    refused_at x0ne-unreadable .local/lib/x0ne "$tmp/home-x0ne-unreadable/.local/lib/x0ne cannot be listed (ls: "
    chmod 0755 "$tmp/home-x0ne-unreadable/.local/lib/x0ne"
fi
# ~/.local/lib/x0ne with a set-group-ID bit, which a directory made in it inherits: the work
# directory, drwx--S---, gives its group nothing and is private all the same. Installed.
under x0ne-setgid .local/lib/x0ne 2755
run x0ne-setgid "$url/good"
check x0ne-setgid "installed (exit $rc); v$version, made there, is $(mode "$ldir/v$version"); no work directory left" \
    sh -c "[ '$rc' = 0 ] && [ -L '$dir/x0ne' ] && [ '$(mode "$ldir/v$version")' = drwxr-sr-x ] && ! ls -d '$ldir'/.install.* >/dev/null 2>&1"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/x0ne-setgid.log"

# What the install makes is 0755 whatever the umask (000 here) or a default ACL of HOME that
# lets others, and an account named in it, write (set as an extended attribute by python3);
# a directory it made that came out writable by others, and that chmod does not change (a
# mount that keeps no mode: a fake mkdir, a fake chmod), is refused before anything is made
# in it.
mkdir "$tmp/umask0"
printf '#!/bin/sh\n# TEST sh under umask 000.\numask 000\nexec sh "$@"\n' >"$tmp/umask0/sh"
chmod 0755 "$tmp/umask0/sh"
SH="$tmp/umask0/sh"
try made-umask000 installed "Linked $tmp/home-made-umask000/.local/bin/x0ne -> " "$url/good"
SH='sh'
check made-umask000 "the four directories it made 0755, v$version too" \
    test "$(for d in "$home/.local" "$home/.local/lib" "$ldir" "$dir" "$ldir/v$version"; do mode "$d"; done | sort -u)" = drwxr-xr-x
check made-umask000 "each made with its mode (mkdir -m), never open and then given chmod go-w" \
    sh -c "! grep -qF 'Removed the write permission' '$tmp/made-umask000.log'"
mkdir -m 0755 "$tmp/home-made-acl"
if python3 -I -c '
import os, struct, sys
# user::rwx, user:4243:rwx, group::r-x, mask::rwx, other::rwx (POSIX ACL, version 2)
e = [(0x01, 7, 0xffffffff), (0x02, 7, 4243), (0x04, 5, 0xffffffff), (0x10, 7, 0xffffffff), (0x20, 7, 0xffffffff)]
os.setxattr(sys.argv[1], "system.posix_acl_default", struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *x) for x in e))' "$tmp/home-made-acl" 2>/dev/null; then
    mkdir "$tmp/home-made-acl/control"
    check made-acl "control: mkdir alone, under umask 022, makes $(mode "$tmp/home-made-acl/control") there" test "$(mode "$tmp/home-made-acl/control")" = drwxrwxrwx
    rmdir "$tmp/home-made-acl/control"
    try made-acl installed "Linked $tmp/home-made-acl/.local/bin/x0ne -> " "$url/good"
    check made-acl "the four directories it made, and v$version, of mode 0755" \
        test "$(for d in "$home/.local" "$home/.local/lib" "$ldir" "$dir" "$ldir/v$version"; do mode "$d"; done | sort -u)" = drwxr-xr-x
    check made-acl "each made with its mode (mkdir -m), never open and then given chmod go-w" \
        sh -c "! grep -qF 'Removed the write permission' '$tmp/made-acl.log'"
else
    echo "skip  made-acl: no default ACL can be set here"
fi
refused_at made-open .local "$tmp/home-made-open/.local is writable by its group or by others (drwxrwxrwx), and chmod go-w did not change that" \
    PATH="$tmp/openmkdir:$tmp/keepchmod:$tmp/nogh" FAKE_MKDIR_OPEN="$tmp/home-made-open/.local" FAKE_CHMOD_DEAF="$tmp/home-made-open/.local"
check made-open "nothing made in it" test -z "$(ls -A "$tmp/home-made-open/.local")"

# ── The work directory ───────────────────────────────────────────────────────
# .install.<pid>, made 0700 in ~/.local/lib/x0ne by mkdir without -p: the downloads, the
# listing and the extraction there (a fake tar notes what it is given, the mode of that
# directory and those of the files in it, each 0600), and nothing left at the end (try).
mkdir "$tmp/tarlog"
cat >"$tmp/tarlog/tar" <<TAR
#!/bin/sh
# TEST fake tar, see above.
for a; do case \$a in *.tar.gz) w=\${a%/*} ;; esac; done
{
    printf 'args %s\n' "\$*"
    printf 'mode %s\n' "\$(ls -ld -- "\$w" | cut -c1-10)"
    printf 'files%s\n' "\$(ls -ln -- "\$w" | awk 'NR > 1 && \$1 !~ /^d/ { m[substr(\$1, 1, 10)] = 1 } END { for (k in m) printf " %s", k }')"
} >>"\$FAKE_TAR_LOG"
exec "$tmp/nogh/tar" "\$@"
TAR
chmod 0755 "$tmp/tarlog/tar"
try work-dir installed "Linked $tmp/home-work-dir/.local/bin/x0ne -> " "$url/good" PATH="$tmp/tarlog:$tmp/nogh" FAKE_TAR_LOG="$tmp/work-dir.tar"
w="$tmp/home-work-dir/.local/lib/x0ne/.install."
check work-dir "tar listed, then extracted, $w<pid>/$asset into $w<pid>, of mode 0700, owner not kept" \
    sh -c "grep -qE '^args -tzf ${w}[0-9]+/$asset\$' '$tmp/work-dir.tar' && grep -qE '^args -tvzf ${w}[0-9]+/$asset\$' '$tmp/work-dir.tar' && grep -qE '^args -xzf ${w}[0-9]+/$asset -C ${w}[0-9]+ --no-same-owner\$' '$tmp/work-dir.tar' && [ \"\$(grep '^mode ' '$tmp/work-dir.tar' | sort -u)\" = 'mode drwx------' ]"
check work-dir "the files the installer wrote there, as tar was run: $(grep '^files' "$tmp/work-dir.tar" | sort -u | tr '\n' ' ')(each -rw-------)" \
    test "$(grep '^files' "$tmp/work-dir.tar" | sort -u)" = "files -rw-------"
# The work directory, or a file the installer wrote there, not private (a mount that keeps no
# mode shows what mkdir -m 0700 or the umask made otherwise): refused, the work directory,
# empty, removed.
: >"$tmp/requests"
try work-open refused "$tmp/home-work-open/.local/lib/x0ne/.install." "$url/good" \
    PATH="$tmp/openmkdir:$tmp/nogh" FAKE_MKDIR_OPEN='*/.install.*' FAKE_MKDIR_MODE=0755
check work-open "no request; it is not private to you (drwxr-xr-x)" \
    sh -c "[ ! -s '$tmp/requests' ] && grep -qF 'is not private to you (drwxr-xr-x' '$tmp/work-open.log'"
# The same, and another account put a directory "replaced" with a program in it (the name
# under which installers before 0.2.0-beta.9 kept the release they were replacing, and put it
# back at the end): refused, and nothing of it is ever installed. The clean-up knows that
# directory only once it is seen private, moves nothing, and removes nothing it did not
# make: what was put there stays where it was.
: >"$tmp/requests"
run work-planted "$url/good" PATH="$tmp/openmkdir:$tmp/nogh" FAKE_MKDIR_OPEN='*/.install.*' FAKE_MKDIR_PLANT=1
check work-planted "refused (exit $rc), no request; no v$version made of what was put there, which stays where it was" \
    sh -c "[ '$rc' != 0 ] && [ ! -s '$tmp/requests' ] && grep -qF 'is not private to you (drwxrwxrwx' '$tmp/work-planted.log' && [ ! -e '$ldir/v$version' ] && [ ! -L '$ldir/v$version' ] && [ ! -e '$dir/x0ne' ] && grep -q 'never verified' '$ldir'/.install.*/replaced/x0ne"
[ "$rc" != 0 ] || sed 's/^/      /' "$tmp/work-planted.log"
: >"$tmp/requests"
try work-file-open refused "/SHA256SUMS is not private to you (-rw-r--r--" "$url/good" PATH="$tmp/keepchmod:$tmp/nogh" FAKE_CHMOD_KEEP='*/.install.*/SHA256SUMS'
check work-file-open "the archive was not requested" sh -c "! grep -qF '/$asset' '$tmp/requests'"
# The receipt, which the script writes there too, held the same way before it is given its
# name in the release's directory: refused, nothing put there.
try work-receipt-open refused "/$receipt is not private to you (-rw-r--r--" "$url/good" PATH="$tmp/keepchmod:$tmp/nogh" FAKE_CHMOD_KEEP="*/.install.*/x0ne-engine-$target/$receipt"
check work-receipt-open "nothing was put in the release's directory" sh -c "[ -z \"\$(ls -A '$ldir/v$version')\" ]"
# The work directory shown as another account's (a mount made with uid=, here a fake ls):
# refused.
try work-not-yours refused "is not private to you (drwx------, uid 4242)" "$url/good" PATH="$tmp/uidls:$tmp/nogh" FAKE_LS_FOREIGN='*/.install.*'
# work-exists: the name of the work directory is there, with two files, one named as a file
# the install writes (made by the sh that then becomes the installer, whose process ID it
# keeps): refused before any request; that directory and its files are left as they were.
mkdir "$tmp/presh"
cat >"$tmp/presh/sh" <<'PRESH'
#!/bin/sh
# TEST sh: makes $FAKE_WORK_UP/.install.<its process ID>, with two files, then becomes sh.
umask 022
mkdir -p "$FAKE_WORK_UP"
mkdir -m 0700 "$FAKE_WORK_UP/.install.$$"
echo kept >"$FAKE_WORK_UP/.install.$$/file"
echo kept >"$FAKE_WORK_UP/.install.$$/SHA256SUMS"
exec sh "$@"
PRESH
chmod 0755 "$tmp/presh/sh"
SH="$tmp/presh/sh"
refused_at work-exists x0ne "cannot make the work directory $tmp/home-work-exists/.local/lib/x0ne/.install." \
    FAKE_WORK_UP="$tmp/home-work-exists/.local/lib/x0ne"
SH='sh'
check work-exists "that directory and its two files kept, nothing installed" \
    sh -c "[ \"\$(cat '$tmp/home-work-exists/.local/lib/x0ne/'.install.*/file)\" = kept ] && [ \"\$(cat '$tmp/home-work-exists/.local/lib/x0ne/'.install.*/SHA256SUMS)\" = kept ] && [ ! -e '$tmp/home-work-exists/.local/bin/x0ne' ]"

# ── x0ne-proxy, the second archive ───────────────────────────────────────────
# The two archives are listed before either is extracted: the six calls of tar, in order.
check work-dir "tar listed the two archives, then extracted them: neither is extracted before both are listed" \
    test "$(grep '^args ' "$tmp/work-dir.tar" | sed "s|$tmp/home-work-dir/.local/lib/x0ne/.install.[0-9]*|W|g")" = "$(printf 'args %s\n' "-tzf W/$asset" "-tvzf W/$asset" "-tzf W/$passet" "-tvzf W/$passet" "-xzf W/$asset -C W --no-same-owner" "-xzf W/$passet -C W --no-same-owner")"
pmax=$(sed -n 's/^MAX_PROXY_ENTRIES=\([0-9]*\)$/\1/p' "$under_test")
check proxy-archive "install.sh: MAX_PROXY_ENTRIES=${pmax:-none}, under the 1100 files of the archive that is past it" test "${pmax:-9999}" -lt 1100
# p_kept <label> <site> <line> <files requested> <calls of tar> [VAR=value ...]: a good
# install, then one from that site (with those variables), refused with <line>. The release's
# directory of the first install as it was, every name in it (snapshot: type, mode, inode,
# times, bytes), with its x0ne-proxy; its commands too; nothing of the installer's left; the
# second run's requests, those files in that order and no other; and its calls of tar (a fake
# notes them), those options in that order: none when nothing may be listed yet, the four
# listings alone when nothing may be extracted.
p_kept() {
    pk_label=$1 pk_site=$2 pk_line=$3 pk_reqs=$4 pk_tar=$5
    shift 5
    run "$pk_label" "$url/good"
    pk_prep=$rc
    snapshot "$ldir/v$version" >"$tmp/$pk_label.before" 2>/dev/null || :
    : >"$tmp/requests"
    : >"$tmp/$pk_label.tar"
    run "$pk_label" "$url/$pk_site" PATH="$tmp/tarlog:$tmp/nogh" FAKE_TAR_LOG="$tmp/$pk_label.tar" "$@"
    snapshot "$ldir/v$version" >"$tmp/$pk_label.after" 2>/dev/null || :
    pk_want=$(for f in $pk_reqs; do printf 'https /%s/download/v%s/%s\n' "$pk_site" "$version" "$f"; done)
    pk_calls=$(grep '^args ' "$tmp/$pk_label.tar" | cut -d ' ' -f 2 | tr '\n' ' ')
    pk_same=0 pk_links=0
    if [ -s "$tmp/$pk_label.before" ] && cmp -s "$tmp/$pk_label.before" "$tmp/$pk_label.after" && [ -f "$ldir/v$version/$pbin" ]; then pk_same=1; fi
    if linked "$dir" "v$version" && ! left "$home"; then pk_links=1; fi
    if [ "$pk_prep" = 0 ] && [ "$rc" != 0 ] && grep -qF -e "$pk_line" "$tmp/$pk_label.log" && [ "$pk_same" = 1 ] && [ "$pk_links" = 1 ] &&
        [ "$(cat "$tmp/requests")" = "$pk_want" ] && [ "$pk_calls" = "$pk_tar" ]; then
        ok "$pk_label: refused (exit $rc), the previous install as it was, nothing left; requested: $(printf '%s' "$pk_reqs" | tr ' ' ','); tar: ${pk_tar:-not run}: $(grep -F -e "$pk_line" "$tmp/$pk_label.log" | head -n 1 | cut -c1-110)"
    else
        ko "$pk_label: the install before exit $pk_prep, then exit $rc; the release's directory as it was, with its x0ne-proxy: $pk_same; commands linked, nothing left: $pk_links; requests: $(tr '\n' ' ' <"$tmp/requests"); tar: ${pk_calls:-not run} (wanted: ${pk_tar:-not run}); expected a refusal with \"$pk_line\""
        sed 's/^/      /' "$tmp/$pk_label.log"
    fi
}
all4="SHA256SUMS SHA256SUMS.sig $asset $passet"
listed4="-tzf -tvzf -tzf -tvzf "
both6="-tzf -tvzf -tzf -tvzf -xzf -xzf "
# Not in the signed list: refused before either archive is requested. Listed and not served,
# of another checksum, or past the cap: refused once the four files were asked for, before
# anything is listed. Never x0ne Engine alone.
p_kept proxy-unlisted punlisted "error: $passet is not listed in SHA256SUMS: refusing to install. Nothing was installed." "SHA256SUMS SHA256SUMS.sig" ""
p_kept proxy-missing pmissing "error: no $passet in v$version, though its SHA256SUMS lists it: x0ne-proxy is installed with x0ne Engine, never one without the other. Nothing was installed." "$all4" ""
p_kept proxy-checksum pbad "error: checksum MISMATCH for $passet: expected " "$all4" ""
p_kept proxy-cap pbig "error: download of $passet failed: larger than the cap of $cap_archive bytes (curl exit 63)" "$all4" ""
# After its checksum, before either archive is extracted: anything but what the release
# packs, where it packs it.
pentry="holds an entry that is not a regular file, as the release packs it: "
for c in "symlink:${pentry}l" "hardlink:${pentry}h" "fifo:${pentry}p" "dirbin:${pentry}d" \
    "dotdot:holds the name ../escape, which the release does not pack" "absolute:holds the name /escape, which the release does not pack" \
    "dotslash:holds the name ./$ptop/, which the release does not pack" "extra:holds the name $ptop/extra, which the release does not pack" \
    "nobin:holds no entry $ptop/$pbin." "notool:holds no entry $ptop/proxy-pins.py." \
    "notoml:holds no entry $ptop/pins/<image>/pins.toml." \
    "deep:holds the name $ptop/pins/x0ne-cvm-0.0.1/model_a/sub/file, which the release does not pack" \
    "hidden:holds the name $ptop/pins/x0ne-cvm-0.0.1/.hidden, which the release does not pack" \
    "dup:holds the name $ptop/README.md twice" "emptydir:holds the directory $ptop/pins/x0ne-cvm-0.0.9/, with no file under it" \
    "fileanddir:holds the name $ptop/pins/x0ne-cvm-0.0.2/both, a file with another under it" \
    "notop:holds no entry $ptop/." "many:holds more than ${pmax:-none} entries"; do
    p_kept "proxy-archive-${c%%:*}" "pcrafted-${c%%:*}" "error: $passet ${c#*:}" "$all4" "$listed4"
    pkinds_tried="${pkinds_tried:-} ${c%%:*}"
done
check proxy-archive "every kind of archive made to be refused was tried:$pkinds_tried" test "${pkinds_tried# }" = "$pkinds_refused"
check proxy-archive-dotdot "nothing named escape made" sh -c "[ ! -e '$tmp/home-proxy-archive-dotdot/.local/lib/escape' ] && [ ! -e '$tmp/home-proxy-archive-dotdot/.local/lib/x0ne/escape' ] && [ ! -e '$tmp/home-proxy-archive-absolute/.local/lib/x0ne/escape' ]"
# The new x0ne must name the x0ne-proxy beside it, at the version installed, the line whole:
# no such line, a line that says more after the version, the line of another version:
# refused once both archives were extracted, nothing replaced, nothing of them left.
p_says="error: the downloaded x0ne --version printed no line \"x0ne-proxy $version\": "
p_kept proxy-no-version-line pnoline "$p_says" "$all4" "$both6"
p_kept proxy-version-suffix psuffix "$p_says" "$all4" "$both6"
p_kept proxy-other-version pother "$p_says" "$all4" "$both6"
# x0ne-proxy gets its second name, beside the x0ne extracted, by a hard link in the work
# directory: refused there (a fake ln), the install says so and stops, nothing replaced.
p_kept proxy-second-name good2 "error: cannot give x0ne-proxy a second name beside the downloaded x0ne (ln: TEST: failed to create hard link: Operation not permitted): a hard link in the work directory" "$all4" "$both6" \
    PATH="$tmp/fakeln:$tmp/tarlog:$tmp/nogh" FAKE_LN=work
# Modes and owners are the installer's, for x0ne-proxy's archive as for the other.
try proxy-archive-modes installed "Installed $tmp/home-proxy-archive-modes/.local/lib/x0ne/v$version" "$url/pcrafted-modes"
check proxy-archive-modes "x0ne-proxy 0755, the files under proxy/ 0644, the directories 0755, all of uid $me, whatever the archive said (4755, 0666, 0777, uid 4242)" \
    proxy_same "$ldir/v$version" "$tmp/www/pcrafted-modes/download/v$version/$passet"
try proxy-archive-dirs000 installed "Installed $tmp/home-proxy-archive-dirs000/.local/lib/x0ne/v$version" "$url/pcrafted-dirs000"
check proxy-archive-dirs000 "installed from an archive whose directories under pins/ are of mode 0000: the files taken out of them, the directories of the install 0755" \
    proxy_same "$ldir/v$version" "$tmp/www/pcrafted-dirs000/download/v$version/$passet"
# proxy, in the release's directory, a link (to a directory elsewhere): the install uses the
# directories themselves; refused before any file is put in place, nothing made where it leads.
h="$tmp/home-proxy-dir-link"
(umask 022 && mkdir -p "$h/.local/lib/x0ne/v$version" "$h/.local/bin" "$tmp/proxy-elsewhere")
ln -s "$tmp/proxy-elsewhere" "$h/.local/lib/x0ne/v$version/proxy"
try proxy-dir-link refused "$h/.local/lib/x0ne/v$version/proxy is a link: the install uses the directories themselves" "$url/good"
check proxy-dir-link "nothing made where the link leads; no file put in the release's directory; said: nothing was installed" \
    sh -c "[ -z \"\$(ls -A '$tmp/proxy-elsewhere')\" ] && [ \"\$(ls -A '$h/.local/lib/x0ne/v$version')\" = proxy ] && grep -qF 'Nothing was installed.' '$tmp/proxy-dir-link.log'"
# What the clean-up cannot remove of what was extracted from x0ne-proxy's archive (a fake rm
# that leaves the two pins.toml in the work directory): each named by its own path, with the
# directories that stay for it; the lock removed; the run fails, though the commands are linked.
# (From good2, whose x0ne-proxy is always the archive made here, with its two images.)
run proxy-cleanup-rm-fails "$url/good2" PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL="*/.install.*/$ptop/pins/*/pins.toml"
pc_linked=0
! linked "$dir" "v$version" || pc_linked=1
check proxy-cleanup-rm-fails "failed (exit $rc) though the commands are linked ($pc_linked): the two pins.toml rm left are named, their directories, pins, the archive's and the work directory with rmdir's own words; the lock removed" \
    sh -c "[ '$rc' = 1 ] && [ '$pc_linked' = 1 ] && grep -qF 'error: the clean-up could not remove:' '$tmp/proxy-cleanup-rm-fails.log' && [ \"\$(grep -c '^  $ldir/\.install\.[0-9]*/$ptop/pins/[^/]*/pins\.toml\$' '$tmp/proxy-cleanup-rm-fails.log')\" = 2 ] && [ \"\$(grep -c '^  $ldir/\.install\.[0-9]*/$ptop/pins/[^/ ]* (.*rmdir: ' '$tmp/proxy-cleanup-rm-fails.log')\" = 2 ] && grep -q '^  $ldir/\.install\.[0-9]*/$ptop/pins (.*rmdir: ' '$tmp/proxy-cleanup-rm-fails.log' && grep -q '^  $ldir/\.install\.[0-9]*/$ptop (.*rmdir: ' '$tmp/proxy-cleanup-rm-fails.log' && grep -q '^  $ldir/\.install\.[0-9]* (.*rmdir: ' '$tmp/proxy-cleanup-rm-fails.log' && [ ! -e '$home/.local/$lockname' ]"
[ "$rc" = 1 ] || sed 's/^/      /' "$tmp/proxy-cleanup-rm-fails.log"
# shellcheck disable=SC2016 # the text that sh runs
check proxy-cleanup-rm-fails "nothing else of that archive is left in the work directory: the two files, under their three directories" \
    sh -c 'cd "$1"/.install.* && [ "$(find . | LC_ALL=C sort | tr "\n" " ")" = ". ./$2 ./$2/pins ./$2/pins/x0ne-cvm-0.0.1 ./$2/pins/x0ne-cvm-0.0.1/pins.toml ./$2/pins/x0ne-cvm-0.0.2 ./$2/pins/x0ne-cvm-0.0.2/pins.toml " ]' sh "$ldir" "$ptop"

# ── --uninstall ──────────────────────────────────────────────────────────────
# The commands x0ne, x0ne-engine and x0ne-engine-proxy of ~/.local/bin that are links to
# ../lib/x0ne/<the name of a release>/<name>; in each directory of ~/.local/lib/x0ne with the
# name of a release, the eight files of a release, each by its name, then that directory if
# it is empty; then ~/.local/lib/x0ne if it is empty; nothing else, and never a directory
# with what it holds. It checks the directories as the install does, and uses none that was
# not there when it was checked.
# uninstall_run <label> [VAR=value ...]: --uninstall with HOME=$tmp/home-<label>; its exit
# status in $rc.
uninstall_run() {
    u_label=$1
    shift
    rc=0
    env PATH="$tmp/nogh" HOME="$tmp/home-$u_label" "$@" sh "$installer" --uninstall >"$tmp/$u_label.uninstall.log" 2>&1 || rc=$?
}
# Two versions, a program of another, and a directory of another in ~/.local/lib.
ARGS="--version 0.0.1-test"
run uninstall "$url/good"
ARGS=
run uninstall "$url/good"
# (Each preparation on what an installer made is an and-or list, which set -e lets fail: on
# an installer that did not make it, the check that follows fails instead.)
{ touch "$dir/other-tool" && mkdir -p "$home/.local/lib/other"; } || true
uninstall_run uninstall
check uninstall "exit $rc: the three commands, v0.0.1-test, v$version and ~/.local/lib/x0ne removed; other-tool, ~/.local/lib/other and ~/.local/bin kept" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$dir')\" = other-tool ] && [ ! -e '$ldir' ] && [ -d '$home/.local/lib/other' ] && grep -qF 'Removed $dir/x0ne-engine-proxy' '$tmp/uninstall.uninstall.log' && grep -qF 'Removed $ldir/v0.0.1-test' '$tmp/uninstall.uninstall.log'"
# Directories of ~/.local/lib/x0ne whose name starts with v and is not the name of a release
# (no install makes them): kept, with what they hold, a file named as a release's included.
run uninstall-not-releases "$url/good"
not_releases="v_notes vendor v1.2 v1.2-rc.3 v1.2alpha.3 v1..2.3 v1.2.3.4 v1.2.3-a_b v1.2.3-"
{
    mkdir "$ldir/v1 backup" && echo yours >"$ldir/v1 backup/LICENSE" && echo yours >"$ldir/v1 backup/x0ne" &&
        for d in $not_releases; do mkdir "$ldir/$d" && echo yours >"$ldir/$d/LICENSE" && echo yours >"$ldir/$d/x0ne"; done &&
        rm -f "$dir/x0ne-engine-proxy" "$dir/x0ne-engine" && ln -s ../lib/x0ne/v1.2-rc.3/x0ne-engine-proxy "$dir/x0ne-engine-proxy" &&
        mkdir "$ldir/1.2.3" && echo yours >"$ldir/1.2.3/x0ne-engine" && ln -s ../lib/x0ne/1.2.3/x0ne-engine "$dir/x0ne-engine"
} || true
uninstall_run uninstall-not-releases
# shellcheck disable=SC2317 # called through check
not_releases_kept() {
    for d in "v1 backup" $not_releases; do
        [ "$(cat "$ldir/$d/LICENSE" 2>/dev/null)" = yours ] && [ "$(cat "$ldir/$d/x0ne" 2>/dev/null)" = yours ] || return 1
    done
    [ ! -e "$ldir/v$version" ] && [ ! -L "$dir/x0ne" ] && [ "$(readlink "$dir/x0ne-engine-proxy")" = ../lib/x0ne/v1.2-rc.3/x0ne-engine-proxy ] &&
        [ "$(readlink "$dir/x0ne-engine")" = ../lib/x0ne/1.2.3/x0ne-engine ] && [ "$(cat "$ldir/1.2.3/x0ne-engine")" = yours ]
}
check uninstall-not-releases "exit $rc: \"v1 backup\", $not_releases kept; v$version and its commands removed; no lock left" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$home/.local/$lockname' ]"
check uninstall-not-releases "those ten kept with their files, and the commands that are links into v1.2-rc.3 and into 1.2.3 (no v)" not_releases_kept
check uninstall-not-releases "the two commands kept are each named, with the reason" \
    sh -c "grep -qxF 'Kept $dir/x0ne-engine: its link is not one this script makes (../lib/x0ne/<version>/x0ne-engine).' '$tmp/uninstall-not-releases.uninstall.log' && grep -qxF 'Kept $dir/x0ne-engine-proxy: its link is not one this script makes (../lib/x0ne/<version>/x0ne-engine-proxy).' '$tmp/uninstall-not-releases.uninstall.log'"
# What a release's directory holds that is not a release's: a file, a directory (with a file
# named as a program): kept, the directory with them, and said; the eight files removed.
run uninstall-by-name "$url/good"
{ echo yours >"$ldir/v$version/notes.txt" && mkdir "$ldir/v$version/sub" && echo yours >"$ldir/v$version/sub/x0ne"; } || true
uninstall_run uninstall-by-name
check uninstall-by-name "exit $rc: the eight files removed, notes.txt and sub/x0ne kept, the directory kept with its receipt and said; no lock left" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$ldir/v$version' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt notes.txt sub ' ] && [ \"\$(cat '$ldir/v$version/sub/x0ne')\" = yours ] && grep -qF 'Kept $ldir/v$version: ' '$tmp/uninstall-by-name.uninstall.log' && grep -qF 'Kept $ldir: ' '$tmp/uninstall-by-name.uninstall.log' && [ ! -L '$dir/x0ne' ] && [ ! -e '$home/.local/$lockname' ]"
# What the uninstall planned to remove and cannot is said, and it fails (exit 1): never a
# success with a file its receipt lists still there. A file that rm leaves (a fake rm):
# named, the seven others, the commands removed. A directory under the name of one of the
# eight is not what the receipt lists: kept with what it holds, and named, which is no
# failure. A release's directory that is empty and
# that rmdir leaves (a fake rmdir, as of a mount point): named, with rmdir's own words. A
# command that rm leaves, the release's files gone before it: named too, the two others
# removed, and the receipt kept for the next run. Never a program left without its command.
run uninstall-file-stays "$url/good"
uninstall_run uninstall-file-stays PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL="*/v$version/NOTICE"
check uninstall-file-stays "failed (exit $rc), NOTICE named, once, and not as something the clean-up left; the seven others and the commands removed, the receipt kept with it; no lock left" \
    sh -c "[ '$rc' = 1 ] && ! grep -qF 'the clean-up could not remove' '$tmp/uninstall-file-stays.uninstall.log' && [ \"\$(grep -c '/NOTICE\$' '$tmp/uninstall-file-stays.uninstall.log')\" = 1 ] && grep -qF 'error: these could not be removed:' '$tmp/uninstall-file-stays.uninstall.log' && ! grep -q '^Kept $ldir/v$version' '$tmp/uninstall-file-stays.uninstall.log' && grep -qxF '  $ldir/v$version/NOTICE' '$tmp/uninstall-file-stays.uninstall.log' && [ \"\$(ls -A '$ldir/v$version' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt NOTICE ' ] && [ ! -L '$dir/x0ne' ] && [ ! -e '$home/.local/$lockname' ]"
run uninstall-dir-at-name "$url/good"
{ rm -f "$ldir/v$version/LICENSE" && mkdir "$ldir/v$version/LICENSE" && echo yours >"$ldir/v$version/LICENSE/file"; } || true
uninstall_run uninstall-dir-at-name
check uninstall-dir-at-name "exit $rc: the directory named LICENSE is not the file the receipt lists: kept with its file, and named; the seven others removed, the receipt kept" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Kept $ldir/v$version/LICENSE: it is not the file its receipt lists' '$tmp/uninstall-dir-at-name.uninstall.log' && [ \"\$(cat '$ldir/v$version/LICENSE/file')\" = yours ] && [ \"\$(ls -A '$ldir/v$version' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt LICENSE ' ]"
run uninstall-dir-stays "$url/good"
uninstall_run uninstall-dir-stays PATH="$tmp/fakerm:$tmp/nogh" FAKE_RMDIR_FAIL="*/v$version"
check uninstall-dir-stays "failed (exit $rc): v$version, empty and still there, named with rmdir's own words" \
    sh -c "[ '$rc' = 1 ] && grep -qF '  $ldir/v$version (rmdir: TEST: cannot remove' '$tmp/uninstall-dir-stays.uninstall.log' && [ -d '$ldir/v$version' ] && [ -z \"\$(ls -A '$ldir/v$version')\" ] && [ ! -e '$home/.local/$lockname' ]"
run uninstall-lib-stays "$url/good"
uninstall_run uninstall-lib-stays PATH="$tmp/fakerm:$tmp/nogh" FAKE_RMDIR_FAIL="*/.local/lib/x0ne"
check uninstall-lib-stays "failed (exit $rc): ~/.local/lib/x0ne, empty and still there, named with rmdir's own words" \
    sh -c "[ '$rc' = 1 ] && grep -qF '  $ldir (rmdir: TEST: cannot remove' '$tmp/uninstall-lib-stays.uninstall.log' && [ -d '$ldir' ] && [ -z \"\$(ls -A '$ldir')\" ]"
run uninstall-link-stays "$url/good"
uninstall_run uninstall-link-stays PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL="*/.local/bin/x0ne-engine"
check uninstall-link-stays "failed (exit $rc): the command x0ne-engine, which rm left, named at the end; the eight files and the two other commands removed, the receipt kept; no lock left" \
    sh -c "[ '$rc' = 1 ] && grep -qxF 'error: these could not be removed:' '$tmp/uninstall-link-stays.uninstall.log' && grep -qxF '  $dir/x0ne-engine' '$tmp/uninstall-link-stays.uninstall.log' && ! grep -qF 'stopped there' '$tmp/uninstall-link-stays.uninstall.log' && [ \"\$(ls -A '$dir')\" = x0ne-engine ] && [ -L '$dir/x0ne-engine' ] && [ \"\$(ls -A '$ldir/v$version')\" = '$receipt' ] && [ ! -e '$home/.local/$lockname' ]"
check uninstall-link-stays "no program is left without its command" paired "$dir" "$ldir/v$version"
uninstall_run uninstall-link-stays
check uninstall-link-stays "then, rm working again: exit $rc, that command, the receipt and the directories removed" \
    sh -c "[ '$rc' = 0 ] && [ -z \"\$(ls -A '$dir')\" ] && [ ! -e '$ldir' ] && grep -qxF 'Removed $dir/x0ne-engine' '$tmp/uninstall-link-stays.uninstall.log'"
# As an ordinary user (root removes whatever the mode): a release's directory that lets none
# of its files go (0555). Its eight files named, all there; not said removed. Its three
# programs stay, so the three commands stay with them, each named: none is removed.
if [ "$me" != 0 ]; then
    run uninstall-release-readonly "$url/good"
    chmod 0555 "$ldir/v$version" 2>/dev/null || true
    uninstall_run uninstall-release-readonly
    chmod 0755 "$ldir/v$version" 2>/dev/null || true
    check uninstall-release-readonly "failed (exit $rc), its eight files and x0ne-proxy named and still there, the receipt with them; proxy, emptied of what its receipt lists, named too: rmdir left it" \
        sh -c "[ '$rc' = 1 ] && [ \"\$(grep -c '^  $ldir/v$version/' '$tmp/uninstall-release-readonly.uninstall.log')\" = 10 ] && grep -q '^  $ldir/v$version/proxy (' '$tmp/uninstall-release-readonly.uninstall.log' && [ -z \"\$(ls -A '$ldir/v$version/proxy')\" ] && [ \"\$(ls -A '$ldir/v$version' | wc -l | tr -d ' ')\" = 11 ] && ! grep -qF 'Removed $ldir/v$version' '$tmp/uninstall-release-readonly.uninstall.log'"
    check uninstall-release-readonly "the three commands, whose programs stay, are still there, each named; none removed" \
        sh -c "for l in $links; do [ \"\$(readlink '$dir/'\$l)\" = ../lib/x0ne/v$version/\$l ] && grep -qxF \"Kept $dir/\$l: $ldir/v$version/\$l, which it leads to, could not be removed.\" '$tmp/uninstall-release-readonly.uninstall.log' || exit 1; done; ! grep -q '^Removed ' '$tmp/uninstall-release-readonly.uninstall.log'"
    check uninstall-release-readonly "no program is left without its command" paired "$dir" "$ldir/v$version"
    # A release's directory that rmdir leaves and that cannot be listed (0300, a file of the
    # user's in it): what it holds is not known, so it is not said kept for that: named, exit 1.
    run uninstall-release-unlistable "$url/good"
    { echo yours >"$ldir/v$version/notes.txt" && chmod 0300 "$ldir/v$version"; } 2>/dev/null || true
    uninstall_run uninstall-release-unlistable
    chmod 0755 "$ldir/v$version" 2>/dev/null || true
    check uninstall-release-unlistable "failed (exit $rc): the directory named with rmdir's own words, the file of the user's still in it" \
        sh -c "[ '$rc' = 1 ] && grep -qF '  $ldir/v$version (rmdir: ' '$tmp/uninstall-release-unlistable.uninstall.log' && [ \"\$(ls -A '$ldir/v$version')\" = notes.txt ]"
fi
# x0ne-proxy and what is under proxy/ go by the receipt as the eight do: the files whose name
# and SHA-256 it lists, then the directories under proxy/ that hold nothing more, the deeper
# first, then the receipt and the release's directory: nothing is left under
# ~/.local/lib/x0ne, and the directories under proxy/ are not said one by one.
run uninstall-proxy "$url/good"
up_there=0
if [ -f "$ldir/v$version/$pbin" ] && [ -n "$(find "$ldir/v$version/proxy/pins" -name pins.toml 2>/dev/null)" ]; then up_there=1; fi
uninstall_run uninstall-proxy
check uninstall-proxy "installed with x0ne-proxy and its pins ($up_there), then --uninstall: exit $rc, ~/.local/lib/x0ne removed with all it held, the commands too; nothing said kept, no line about proxy/" \
    sh -c "[ '$up_there' = 1 ] && [ '$rc' = 0 ] && [ ! -e '$ldir' ] && [ -z \"\$(ls -A '$dir')\" ] && ! grep -q '^Kept /' '$tmp/uninstall-proxy.uninstall.log' && grep -qxF 'Removed $ldir/v$version' '$tmp/uninstall-proxy.uninstall.log' && ! grep -qF '/proxy' '$tmp/uninstall-proxy.uninstall.log' && [ ! -e '$home/.local/$lockname' ]"
# A pins file changed since the install is not the file its receipt lists: kept, and named,
# with the directories above it and the receipt; every other file, and the commands, removed.
run uninstall-pins-changed "$url/good"
pin=$(cd "$ldir/v$version" 2>/dev/null && find proxy/pins -mindepth 2 -maxdepth 2 -name pins.toml 2>/dev/null | LC_ALL=C sort | head -n 1) || pin=
{ [ -n "$pin" ] && echo "yours = true" >>"$ldir/v$version/$pin"; } || true
uninstall_run uninstall-pins-changed
# shellcheck disable=SC2016 # the text that sh runs
check uninstall-pins-changed "exit $rc: ${pin:-no pins.toml}, changed since the install, kept and named; the three directories above it and the receipt kept; every other file of the release, every other directory under proxy/ and the commands removed" \
    sh -c '[ -n "$5" ] && [ "$1" = 0 ] && grep -qxF "Kept $2/$5: it is not the file its receipt lists (another SHA-256, or no regular file)." "$3" && grep -q "yours = true" "$2/$5" && [ "$(cd "$2" && find . ! -type d | LC_ALL=C sort | tr "\n" " ")" = "./$4 ./$5 " ] && [ "$(cd "$2" && find . -type d | LC_ALL=C sort | tr "\n" " ")" = ". ./proxy ./proxy/pins ./${5%/*} " ] && [ -z "$(ls -A "$6")" ] && ! grep -qF "could not be removed" "$3"' \
    sh "$rc" "$ldir/v$version" "$tmp/uninstall-pins-changed.uninstall.log" "$receipt" "$pin" "$dir"
uninstall_run uninstall-pins-changed
# shellcheck disable=SC2016 # the text that sh runs
check uninstall-pins-changed "again: exit $rc, that file kept and named still, as it was" \
    sh -c '[ -n "$4" ] && [ "$1" = 0 ] && grep -qxF "Kept $2/$4: it is not the file its receipt lists (another SHA-256, or no regular file)." "$3" && grep -q "yours = true" "$2/$4"' \
    sh "$rc" "$ldir/v$version" "$tmp/uninstall-pins-changed.uninstall.log" "$pin"
# A file of the user's under proxy/: the directory that holds it is kept, which is said, and
# is no failure; those above it and the receipt stay with it; the rest is removed.
run uninstall-proxy-yours "$url/good"
{ echo yours >"$ldir/v$version/proxy/pins/notes.txt"; } 2>/dev/null || true
uninstall_run uninstall-proxy-yours
# shellcheck disable=SC2016 # the text that sh runs
check uninstall-proxy-yours "exit $rc: notes.txt, put under proxy/pins since, kept; that directory kept and said; proxy, the release's directory and its receipt kept above it; everything else removed" \
    sh -c '[ "$1" = 0 ] && grep -qxF "Kept $2/proxy/pins: it is not empty." "$3" && [ "$(cd "$2" && find . | LC_ALL=C sort | tr "\n" " ")" = ". ./$4 ./proxy ./proxy/pins ./proxy/pins/notes.txt " ] && [ "$(cat "$2/proxy/pins/notes.txt")" = yours ] && ! grep -qF "could not be removed" "$3"' \
    sh "$rc" "$ldir/v$version" "$tmp/uninstall-proxy-yours.uninstall.log" "$receipt"
# A directory under proxy/ that is empty and that rmdir leaves (a fake rmdir): named, with
# rmdir's own words, exit 1; those above it and the receipt kept, for the next run.
run uninstall-proxy-dir-stays "$url/good"
uninstall_run uninstall-proxy-dir-stays PATH="$tmp/fakerm:$tmp/nogh" FAKE_RMDIR_FAIL="*/v$version/proxy/pins"
check uninstall-proxy-dir-stays "failed (exit $rc): proxy/pins, empty and still there, named with rmdir's own words; proxy and the release's directory above it kept, the receipt too; no lock left" \
    sh -c "[ '$rc' = 1 ] && grep -qF '  $ldir/v$version/proxy/pins (rmdir: TEST: cannot remove' '$tmp/uninstall-proxy-dir-stays.uninstall.log' && [ -d '$ldir/v$version/proxy/pins' ] && [ -z \"\$(ls -A '$ldir/v$version/proxy/pins')\" ] && [ \"\$(ls -A '$ldir/v$version' | LC_ALL=C sort | tr '\n' ' ')\" = '$receipt proxy ' ] && [ ! -e '$home/.local/$lockname' ]"
uninstall_run uninstall-proxy-dir-stays
check uninstall-proxy-dir-stays "then, rmdir working again: exit $rc, those directories, the receipt and ~/.local/lib/x0ne removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$ldir' ] && grep -qxF 'Removed $ldir/v$version' '$tmp/uninstall-proxy-dir-stays.uninstall.log'"
# proxy made a link since (to the directory itself, moved elsewhere): not followed. It is
# kept, which is said once; what it leads to is as it was, every name in it (snapshot); the
# eight files, x0ne-proxy and the commands are removed.
run uninstall-proxy-link "$url/good"
{ mv "$ldir/v$version/proxy" "$tmp/proxy-moved" && ln -s "$tmp/proxy-moved" "$ldir/v$version/proxy"; } 2>/dev/null || true
snapshot "$tmp/proxy-moved" >"$tmp/proxy-moved.before" 2>/dev/null || :
uninstall_run uninstall-proxy-link
snapshot "$tmp/proxy-moved" >"$tmp/proxy-moved.after" 2>/dev/null || :
# shellcheck disable=SC2016 # the text that sh runs
check uninstall-proxy-link "exit $rc: proxy, a link, kept and said once, not followed: what it leads to as it was; the eight files, x0ne-proxy and the commands removed; the release's directory kept with its receipt" \
    sh -c '[ "$1" = 0 ] && [ "$(grep -c "^Kept $2/proxy: it is not a directory (a link is not followed)" "$3")" = 1 ] && [ -L "$2/proxy" ] && [ "$(ls -A "$2" | LC_ALL=C sort | tr "\n" " ")" = "$4 proxy " ] && [ -s "$5.before" ] && cmp -s "$5.before" "$5.after" && [ -z "$(ls -A "$6")" ]' \
    sh "$rc" "$ldir/v$version" "$tmp/uninstall-proxy-link.uninstall.log" "$receipt" "$tmp/proxy-moved" "$dir"
# Lines of a receipt that would lead out of proxy/, or deeper than an install goes, name
# nothing: with .., an empty name, a name that starts with a dot, a path from /, five names;
# each with the SHA-256 of a file that is there. None of those files is removed; what the
# receipt lists as an install writes it is removed.
run uninstall-receipt-out "$url/good"
ur_there=0
[ ! -f "$ldir/v$version/$pbin" ] || ur_there=1
{
    echo yours >"$home/.local/outside.txt" && os=$(sha "$home/.local/outside.txt") &&
        mkdir -p "$ldir/v$version/proxy/a/b/c/d" && echo yours >"$ldir/v$version/proxy/a/b/c/d/e" && echo yours >"$ldir/v$version/proxy/.hidden" &&
        printf '%s  %s\n' "$os" "proxy/../../../../outside.txt" "$os" "proxy/a/b/c/d/e" "$os" "proxy/.hidden" "$os" "proxy//a" "$os" "proxy/" \
            "$os" "$home/.local/outside.txt" "$os" "../../outside.txt" "$os" "x0ne-proxy/../../../outside.txt" >>"$ldir/v$version/$receipt"
} 2>/dev/null || true
uninstall_run uninstall-receipt-out
# shellcheck disable=SC2016 # the text that sh runs
check uninstall-receipt-out "installed with x0ne-proxy ($ur_there), then --uninstall: exit $rc; the file outside, the file five names deep and the hidden one kept as they were; x0ne-proxy and what the receipt lists as an install writes it removed; proxy kept for what it holds, and said" \
    sh -c '[ "$7" = 1 ] && [ "$1" = 0 ] && [ "$(cat "$5/.local/outside.txt")" = yours ] && [ "$(cd "$2" && find . ! -type d | LC_ALL=C sort | tr "\n" " ")" = "./$4 ./proxy/.hidden ./proxy/a/b/c/d/e " ] && grep -qxF "Kept $2/proxy: it is not empty." "$3" && ! grep -qF outside.txt "$3" && [ -z "$(ls -A "$6")" ]' \
    sh "$rc" "$ldir/v$version" "$tmp/uninstall-receipt-out.uninstall.log" "$receipt" "$home" "$dir" "$ur_there"
# What ~/.local/lib/x0ne holds is listed once, by ls, before anything is removed: a listing
# that fails (a fake ls, as on a read error) fails the uninstall there, the commands and the
# release as they were; never an uninstall that removes the commands, finds no release, and
# ends well. An install is refused alike, before any request.
run uninstall-list-fails "$url/good"
uninstall_run uninstall-list-fails PATH="$tmp/fakelock:$tmp/nogh" FAKE_LS_FAIL="$ldir"
check uninstall-list-fails "failed (exit $rc): ~/.local/lib/x0ne cannot be listed, ls's words given; nothing removed, the commands and the eight files there, no lock left" \
    sh -c "[ '$rc' = 1 ] && grep -qF '$ldir cannot be listed (ls: TEST: cannot open directory' '$tmp/uninstall-list-fails.uninstall.log' && grep -qF 'Nothing was removed.' '$tmp/uninstall-list-fails.uninstall.log' && ! grep -q '^Removed ' '$tmp/uninstall-list-fails.uninstall.log' && [ -L '$dir/x0ne' ] && [ -L '$dir/x0ne-engine-proxy' ] && [ \"\$(ls -A '$ldir/v$version' | wc -l | tr -d ' ')\" = 11 ] && [ ! -e '$home/.local/$lockname' ]"
refused_at uninstall-list-fails "$ldir" "$ldir cannot be listed (ls: TEST: cannot open directory" PATH="$tmp/fakelock:$tmp/nogh" FAKE_LS_FAIL="$ldir"
# The names of that list are the names themselves, whatever QUOTING_STYLE the caller exported
# (GNU ls reads it: with c, each name comes in double quotes, and none would be a release's):
# every release is found and removed, exit 0.
run uninstall-quoting "$url/good"
uninstall_run uninstall-quoting QUOTING_STYLE=c
check uninstall-quoting "exit $rc with QUOTING_STYLE=c exported: the commands, v$version and ~/.local/lib/x0ne removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$ldir' ] && [ ! -L '$dir/x0ne' ] && grep -qF 'Removed $ldir/v$version' '$tmp/uninstall-quoting.uninstall.log'"
# A file of the user's in a release's directory whose name is a line feed, which $(...) drops
# from what ls prints: the directory holds something all the same, and is kept for it: said,
# exit 0, never taken for an empty directory that would not go.
run uninstall-lf-name "$url/good"
lfname=$(printf '\n.')
lfname=${lfname%.}
{ echo yours >"$ldir/v$version/$lfname"; } 2>/dev/null || true
uninstall_run uninstall-lf-name
check uninstall-lf-name "exit $rc: the file named by a line feed kept, the directory kept and said" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Kept $ldir/v$version: ' '$tmp/uninstall-lf-name.uninstall.log' && ! grep -qF 'could not be removed' '$tmp/uninstall-lf-name.uninstall.log' && [ \"\$(cat \"\$1\")\" = yours ] && [ ! -L '$dir/x0ne' ]" sh "$ldir/v$version/$lfname"
# Under a sh that expands no pattern (sh -f): install.sh turns pathname expansion on, and
# finds every release's directory all the same. Two versions installed so, then removed so.
SH="$tmp/noglob/sh"
ARGS="--version 0.0.1-test"
run uninstall-noglob "$url/good"
ARGS=
try uninstall-noglob installed "Linked $tmp/home-uninstall-noglob/.local/bin/x0ne -> ../lib/x0ne/v$version/x0ne" "$url/good"
SH='sh'
rc=0
env PATH="$tmp/nogh" HOME="$home" "$tmp/noglob/sh" "$installer" --uninstall >"$tmp/uninstall-noglob.uninstall.log" 2>&1 || rc=$?
check uninstall-noglob "exit $rc under sh -f: v0.0.1-test, v$version, ~/.local/lib/x0ne and the commands removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$ldir' ] && [ ! -L '$dir/x0ne' ] && grep -qF 'Removed $ldir/v0.0.1-test' '$tmp/uninstall-noglob.uninstall.log' && grep -qF 'Removed $ldir/v$version' '$tmp/uninstall-noglob.uninstall.log'"
# --uninstall removes every version: with --version, which it would not read, it is refused
# before anything is removed, whatever the order and the form (--version <v>, --version=<v>,
# an empty one): the two versions and the three commands as they were. X0NE_ENGINE_VERSION
# is another thing: an install reads it, --uninstall does not, and with it exported (to one
# of the two versions) all of it is removed.
ARGS="--version 0.0.1-test"
run uninstall-version "$url/good"
ARGS=
run uninstall-version "$url/good"
# shellcheck disable=SC2317 # called through check
both_versions_there() {
    for l in $links; do [ "$(readlink "$dir/$l")" = "../lib/x0ne/v$version/$l" ] || return 1; done
    [ -f "$ldir/v0.0.1-test/x0ne" ] && [ -f "$ldir/v$version/x0ne" ] && ! left "$home"
}
uv=0
for a in "--uninstall --version 0.0.1-test" "--version 0.0.1-test --uninstall" "--uninstall --version=0.0.1-test" \
    "--version= --uninstall" "--uninstall --version="; do
    uv=$((uv + 1))
    rc=0
    # shellcheck disable=SC2086 # $a is two or three arguments
    env PATH="$tmp/nogh" HOME="$home" sh "$installer" $a >"$tmp/uninstall-version-$uv.log" 2>&1 || rc=$?
    check "uninstall-version ($a)" "refused (exit $rc): --uninstall removes every version; the two versions and the commands as they were" \
        sh -c "[ '$rc' != 0 ] && grep -qF -e '--uninstall removes every version' '$tmp/uninstall-version-$uv.log' && grep -qF 'Nothing was removed.' '$tmp/uninstall-version-$uv.log' && ! grep -q '^Removed ' '$tmp/uninstall-version-$uv.log'"
    check "uninstall-version ($a)" "the two versions and the three commands still there" both_versions_there
done
uninstall_run uninstall-version X0NE_ENGINE_VERSION=0.0.1-test
check uninstall-version "with X0NE_ENGINE_VERSION=0.0.1-test exported: exit $rc, not read: the two versions, the commands and ~/.local/lib/x0ne removed" \
    sh -c "[ '$rc' = 0 ] && [ ! -e '$ldir' ] && [ ! -L '$dir/x0ne' ] && grep -qF 'Removed $ldir/v0.0.1-test' '$tmp/uninstall-version.uninstall.log' && grep -qF 'Removed $ldir/v$version' '$tmp/uninstall-version.uninstall.log'"
# What is not this script's: a command that is a file, one that links to <the name of a
# release>/<its name> beside it (not under ../lib/x0ne), one that leads out of
# ~/.local/lib/x0ne through .., the name of a release that is a link (and what it leads to):
# kept.
run uninstall-foreign "$url/good"
mkdir -m 0755 "$tmp/precious"
echo precious >"$tmp/precious/file"
echo precious >"$tmp/precious/x0ne"
{
    rm -f "$dir/x0ne" "$dir/x0ne-engine" "$dir/x0ne-engine-proxy" &&
        echo mine >"$dir/x0ne" &&
        ln -s v9.9.6/x0ne-engine "$dir/x0ne-engine" &&
        ln -s "../lib/x0ne/../../precious/x0ne-engine-proxy" "$dir/x0ne-engine-proxy" &&
        ln -s "$tmp/precious" "$ldir/v9.9.8"
} || true
uninstall_run uninstall-foreign
check uninstall-foreign "the link named as a release is kept, and named: it is not a directory" \
    grep -qxF "Kept $ldir/v9.9.8: it is not a directory (a link is not followed); nothing in it is removed (docs/install.md says how, by hand)." "$tmp/uninstall-foreign.uninstall.log"
check uninstall-foreign "the three commands kept are each named: a file, a link beside it, a link that leads out with .." \
    sh -c "grep -qxF 'Kept $dir/x0ne: it is no link, and the commands of this script are links.' '$tmp/uninstall-foreign.uninstall.log' && [ \"\$(grep -c '^Kept $dir/x0ne-engine.*: its link is not one this script makes' '$tmp/uninstall-foreign.uninstall.log')\" = 2 ]"
check uninstall-foreign "exit $rc: the three commands kept, the link named as a release and what it leads to kept, v$version removed" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(cat '$dir/x0ne')\" = mine ] && [ -L '$dir/x0ne-engine' ] && [ -L '$dir/x0ne-engine-proxy' ] && [ -L '$ldir/v9.9.8' ] && [ \"\$(cat '$tmp/precious/file')\" = precious ] && [ \"\$(cat '$tmp/precious/x0ne')\" = precious ] && [ ! -e '$ldir/v$version' ]"
# Links that name ~/.local/lib/x0ne but are not what this script makes: through a link
# there that has the name of a release (to an install of another), by two parts, or with a
# final line feed (which $(...) would drop): kept, and what they lead to.
run uninstall-links "$url/good"
mkdir -m 0755 "$tmp/indep"
echo indep >"$tmp/indep/x0ne"
lf=$(printf '../lib/x0ne/v%s/x0ne-engine\n.' "$version")
{
    ln -s "$tmp/indep" "$ldir/v9.9.7" &&
        rm -f "$dir/x0ne" "$dir/x0ne-engine" "$dir/x0ne-engine-proxy" &&
        ln -s ../lib/x0ne/v9.9.7/x0ne "$dir/x0ne" &&
        ln -s "${lf%.}" "$dir/x0ne-engine" &&
        ln -s "../lib/x0ne/v$version/sub/x0ne-engine-proxy" "$dir/x0ne-engine-proxy"
} || true
uninstall_run uninstall-links
check uninstall-links "the link named as a release is kept, and named: it is not a directory" \
    grep -qF "Kept $ldir/v9.9.7: it is not a directory (a link is not followed)" "$tmp/uninstall-links.uninstall.log"
check uninstall-links "the three commands kept are each named: one into a link named as a release (no receipt lists it), one with a final line feed, one by two parts" \
    sh -c "grep -qxF 'Kept $dir/x0ne: no receipt of this script in $ldir/v9.9.7 lists it.' '$tmp/uninstall-links.uninstall.log' && [ \"\$(grep -c '^Kept $dir/x0ne-engine.*: its link is not one this script makes' '$tmp/uninstall-links.uninstall.log')\" = 2 ]"
check uninstall-links "exit $rc: the three links kept, v9.9.7 and what it leads to kept, v$version removed" \
    sh -c "[ '$rc' = 0 ] && [ -L '$dir/x0ne' ] && [ -L '$dir/x0ne-engine' ] && [ -L '$dir/x0ne-engine-proxy' ] && [ -L '$ldir/v9.9.7' ] && [ \"\$(cat '$tmp/indep/x0ne')\" = indep ] && [ ! -e '$ldir/v$version' ]"
# Links into a directory of ~/.local/lib/x0ne that has not the name of a release (an install
# of another, "local edition"; the old bin), or to a release's file by its absolute path,
# which this script never makes: kept.
run uninstall-other-names "$url/good"
{
    mkdir "$ldir/local edition" && echo indep >"$ldir/local edition/x0ne" &&
        rm -f "$dir/x0ne" "$dir/x0ne-engine" "$dir/x0ne-engine-proxy" &&
        ln -s "../lib/x0ne/local edition/x0ne" "$dir/x0ne" &&
        ln -s ../lib/x0ne/bin/x0ne-engine "$dir/x0ne-engine" &&
        ln -s "$ldir/v$version/x0ne-engine-proxy" "$dir/x0ne-engine-proxy"
} || true
uninstall_run uninstall-other-names
check uninstall-other-names "the three commands kept are each named: into \"local edition\", into bin (which is not there), by a whole path" \
    sh -c "[ \"\$(grep -c '^Kept $dir/x0ne.*: its link is not one this script makes' '$tmp/uninstall-other-names.uninstall.log')\" = 2 ] && grep -qxF 'Kept $dir/x0ne-engine: no receipt of this script in $ldir/bin lists it.' '$tmp/uninstall-other-names.uninstall.log'"
check uninstall-other-names "exit $rc: the three links kept, \"local edition\" and its file kept, v$version removed" \
    sh -c "[ '$rc' = 0 ] && [ -L '$dir/x0ne' ] && [ -L '$dir/x0ne-engine' ] && [ -L '$dir/x0ne-engine-proxy' ] && [ \"\$(cat '$ldir/local edition/x0ne')\" = indep ] && [ ! -e '$ldir/v$version' ]"
# A command's link that cannot be read (a read error: a fake readlink that prints, then
# fails): the uninstall stops there, with an error, before any release is removed.
run uninstall-readlink-fails "$url/good"
uninstall_run uninstall-readlink-fails PATH="$tmp/plantlink:$tmp/nogh" FAKE_READLINK_FAIL='*/.local/bin/x0ne'
check uninstall-readlink-fails "stopped (exit $rc), the link named; the commands and v$version as they were" \
    sh -c "[ '$rc' != 0 ] && grep -qF 'the link $dir/x0ne cannot be read (readlink)' '$tmp/uninstall-readlink-fails.uninstall.log' && [ -L '$dir/x0ne' ] && [ -L '$dir/x0ne-engine-proxy' ] && [ -f '$ldir/v$version/x0ne' ]"
# ~/.local/lib missing when the directories are checked, then made before the releases'
# directories are looked for (a fake readlink makes ~/.local/lib/x0ne/v9.9.9 as it reads the
# command's link), with a file named as a release's: nothing there removed, nor the link,
# which no receipt lists.
h="$tmp/home-uninstall-unchecked"
(umask 022 && mkdir -p "$h/.local/bin")
ln -s "../lib/x0ne/v$version/x0ne" "$h/.local/bin/x0ne"
uninstall_run uninstall-unchecked PATH="$tmp/plantlink:$tmp/nogh" FAKE_PLANT="$h/.local/lib/x0ne/v9.9.9"
check uninstall-unchecked "exit $rc: what was made after the check kept, a file named x0ne included; the link, which no receipt lists, kept and named" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(cat '$h/.local/lib/x0ne/v9.9.9/file')\" = planted ] && [ \"\$(cat '$h/.local/lib/x0ne/v9.9.9/x0ne')\" = planted ] && [ -L '$h/.local/bin/x0ne' ] && grep -qF 'Kept $h/.local/bin/x0ne: no receipt of this script in $h/.local/lib/x0ne/v$version lists it' '$tmp/uninstall-unchecked.uninstall.log'"
# A link in ~/.local/lib/x0ne that leads to ~/.local/bin: not followed, kept; the install
# made beside it removed.
uninstall_run lib-link-to-bin
check uninstall-lib-link-to-bin "exit $rc: the commands and v$version removed, the link kept" \
    sh -c "[ '$rc' = 0 ] && [ -z \"\$(ls -A '$tmp/home-lib-link-to-bin/.local/bin')\" ] && [ \"\$(ls -A '$tmp/home-lib-link-to-bin/.local/lib/x0ne')\" = bin ] && [ -L '$tmp/home-lib-link-to-bin/.local/lib/x0ne/bin' ]"
# Nothing installed: nothing to remove, nothing made.
mkdir -m 0755 "$tmp/home-uninstall-nothing"
uninstall_run uninstall-nothing
check uninstall-nothing "exit $rc, nothing made in HOME" sh -c "[ '$rc' = 0 ] && [ -z \"\$(ls -A '$tmp/home-uninstall-nothing')\" ]"
# A directory others can write: given chmod go-w first, as by an install, which is said;
# then the uninstall, which removes by name alone.
for c in .local/bin:bin .local/lib/x0ne:x0ne; do
    p=${c%%:*} l=uninstall-${c#*:}-open
    run "$l" "$url/good"
    chmod 0777 "$home/$p"
    uninstall_run "$l"
    check "$l" "exit $rc: $p given chmod go-w, said; the commands, v$version and ~/.local/lib/x0ne removed" \
        sh -c "[ '$rc' = 0 ] && grep -qF 'Removed the write permission of group and others on $home/$p (chmod go-w; it was drwxrwxrwx)' '$tmp/$l.uninstall.log' && [ ! -L '$dir/x0ne' ] && [ ! -e '$ldir' ] && [ '$(mode "$dir")' = drwxr-xr-x ]"
done
# A directory that cannot be searched, or ~/.local/lib/x0ne that cannot be read (not as
# root): refused, nothing removed.
if [ "$me" != 0 ]; then
    run uninstall-unsearchable "$url/good"
    chmod 0600 "$home/.local"
    uninstall_run uninstall-unsearchable
    chmod 0755 "$home/.local"
    check uninstall-unsearchable "refused (exit $rc), ~/.local named, nothing removed" \
        sh -c "[ '$rc' != 0 ] && grep -qF '$home/.local cannot be searched' '$tmp/uninstall-unsearchable.uninstall.log' && [ -L '$dir/x0ne' ] && [ -f '$ldir/v$version/x0ne' ]"
    # ~/.local/lib/x0ne that can be searched but not read (0300): its directories cannot be listed.
    run uninstall-unreadable "$url/good"
    chmod 0300 "$ldir"
    uninstall_run uninstall-unreadable
    chmod 0755 "$ldir"
    check uninstall-unreadable "refused (exit $rc), ~/.local/lib/x0ne named, nothing removed" \
        sh -c "[ '$rc' != 0 ] && grep -qF '$ldir cannot be listed (ls: ' '$tmp/uninstall-unreadable.uninstall.log' && grep -qF 'Nothing was removed.' '$tmp/uninstall-unreadable.uninstall.log' && [ -L '$dir/x0ne' ] && [ -f '$ldir/v$version/x0ne' ]"
fi
# A release's directory that is a mount point (of a directory of data, with a file named as
# a program and another, and a receipt that lists the first): what the receipt lists removed
# from it and nothing else, the mount point kept and said, exit 0. Only root mounts, and only where unshare gives a namespace to mount in.
if [ "$can_mount" = 1 ]; then
    h="$tmp/home-uninstall-mount"
    (umask 022 && mkdir -p "$h/.local/lib/x0ne/v0.0.1-test" "$h/.local/bin" "$tmp/data/deep")
    echo data >"$tmp/data/x0ne"
    echo data >"$tmp/data/other"
    echo data >"$tmp/data/deep/x0ne"
    (umask 077 && printf '%s  x0ne\n' "$(sha "$tmp/data/x0ne")" >"$tmp/data/$receipt")
    rc=0
    # shellcheck disable=SC2016 # the text that sh runs
    in_mount_ns 'mount --bind "$1" "$2/.local/lib/x0ne/v0.0.1-test"; shift; shift; exec "$@"' sh "$tmp/data" "$h" \
        env PATH="$tmp/nogh" HOME="$h" sh "$installer" --uninstall >"$tmp/uninstall-mount.log" 2>&1 || rc=$?
    check uninstall-mount "exit $rc: of the mounted directory, x0ne, which its receipt lists, removed; other and deep/x0ne kept; the mount point and the receipt kept and said" \
        sh -c "[ '$rc' = 0 ] && [ ! -e '$tmp/data/x0ne' ] && [ \"\$(cat '$tmp/data/other')\" = data ] && [ \"\$(cat '$tmp/data/deep/x0ne')\" = data ] && [ -f '$tmp/data/$receipt' ] && [ -d '$h/.local/lib/x0ne/v0.0.1-test' ] && grep -qF 'Kept $h/.local/lib/x0ne/v0.0.1-test: it is not empty (its receipt stays' '$tmp/uninstall-mount.log'"
    # A mount point there that holds a receipt and nothing else: rmdir cannot remove it, and
    # nothing in it says why it would stay: named with rmdir's own words, and the uninstall fails.
    h="$tmp/home-uninstall-mount-empty"
    (umask 022 && mkdir -p "$h/.local/lib/x0ne/v0.0.1-test" "$h/.local/bin" "$tmp/data-empty")
    (umask 077 && : >"$tmp/data-empty/$receipt")
    rc=0
    # shellcheck disable=SC2016 # the text that sh runs
    in_mount_ns 'mount --bind "$1" "$2/.local/lib/x0ne/v0.0.1-test"; shift; shift; exec "$@"' sh "$tmp/data-empty" "$h" \
        env PATH="$tmp/nogh" HOME="$h" sh "$installer" --uninstall >"$tmp/uninstall-mount-empty.log" 2>&1 || rc=$?
    check uninstall-mount-empty "failed (exit $rc): the mount point, empty, named with rmdir's own words" \
        sh -c "[ '$rc' = 1 ] && grep -qF '  $h/.local/lib/x0ne/v0.0.1-test (rmdir: ' '$tmp/uninstall-mount-empty.log'"
fi

# ── One install or uninstall at a time ───────────────────────────────────────
# ~/.local/.x0ne-install.lock, a directory that mkdir makes or fails at, taken once HOME and
# ~/.local passed their checks, before ~/.local/lib/x0ne and ~/.local/bin are looked at, by
# an install and by --uninstall, and removed on every way out (try and left, above: none is
# ever left). One that is there: refused before any request, the message naming it and the
# rmdir that removes one a killed run left; and never removed by the run it refused. Once
# it is removed: installed.
run lock-held "$url/good"
lk="$home/.local/$lockname"
mkdir "$lk" 2>/dev/null || true
# shellcheck disable=SC2016 # $HOME is printed as it is written, for a shell to read
refused_at lock-held "$lk" "$lk is there: another install or uninstall is at work, or one that was killed left it. Nothing was installed. If none is running: rmdir \"\$HOME/.local/$lockname\", then run this script again."
check lock-held "the lock it did not take is still there, and the install as it was" sh -c "[ -d '$lk' ] && [ -f '$ldir/v$version/x0ne' ]"
uninstall_run lock-held
check lock-held "--uninstall refused (exit $rc) alike: nothing removed, the lock still there" \
    sh -c "[ '$rc' != 0 ] && grep -qF '$lk is there: another install or uninstall is at work' '$tmp/lock-held.uninstall.log' && grep -qF 'Nothing was removed.' '$tmp/lock-held.uninstall.log' && [ -d '$lk' ] && [ -L '$dir/x0ne' ] && [ -f '$ldir/v$version/x0ne' ]"
# What precedes the lock is the check of HOME and of ~/.local, which is given chmod go-w
# when its group or others can write it: that stays after the refusal, and is said. What is
# under the lock is not reached: ~/.local/bin, as open, is left as it is.
chmod 0775 "$home/.local" 2>/dev/null || true
chmod 0777 "$dir" 2>/dev/null || true
: >"$tmp/requests"
run lock-held "$url/good"
check lock-held "refused again (exit $rc), before any request; ~/.local was given chmod go-w before the lock, which is said and stays ($(mode "$home/.local")); ~/.local/bin, under the lock, is as it was ($(mode "$dir"))" \
    sh -c "[ '$rc' != 0 ] && [ ! -s '$tmp/requests' ] && grep -qF '$lk is there' '$tmp/lock-held.log' && grep -qF 'Removed the write permission of group and others on $home/.local (chmod go-w; it was drwxrwxr-x)' '$tmp/lock-held.log' && [ '$(mode "$home/.local")' = drwxr-xr-x ] && [ '$(mode "$dir")' = drwxrwxrwx ] && ! grep -qF '$dir (chmod' '$tmp/lock-held.log'"
chmod 0755 "$dir" 2>/dev/null || true
rmdir "$lk" 2>/dev/null || true
try lock-held installed "Installed $ldir/v$version" "$url/good2"
# The command the refusal prints removes the lock when a shell reads it as it is, under a
# HOME whose path holds a space: "$HOME/..." in double quotes, not the path split in two.
run "lock space" "$url/good"
mkdir "$home/.local/$lockname" 2>/dev/null || true
run "lock space" "$url/good2"
lock_cmd=$(sed -n 's/.* If none is running: \(rmdir .*\), then run this script again\.$/\1/p' "$tmp/lock space.log")
# shellcheck disable=SC2016 # the text that sh runs
check lock-space "refused (exit $rc); the command it prints, read by a shell under that HOME, removes the lock: $lock_cmd" \
    sh -c '[ "$1" != 0 ] && [ "$2" = "rmdir \"\$HOME/.local/$4\"" ] && env HOME="$3" sh -c "$2" && [ ! -e "$3/.local/$4" ]' sh "$rc" "$lock_cmd" "$home" "$lockname"
rmdir "$home/.local/$lockname" 2>/dev/null || true
# A lock that cannot be made for another reason (~/.local does not let you write, not as
# root): refused with mkdir's own words, and no other run is named.
if [ "$me" != 0 ]; then
    run lock-unwritable "$url/good"
    chmod 0555 "$home/.local" 2>/dev/null || true
    refused_at lock-unwritable "$home/.local" "cannot make $home/.local/$lockname (mkdir: "
    check lock-unwritable "no other run named" sh -c "! grep -qF 'another install' '$tmp/lock-unwritable.log'"
    chmod 0755 "$home/.local" 2>/dev/null || true
fi
# What the clean-up cannot remove (a fake rm that leaves SHA256SUMS in the work directory, as
# on a write error): it goes on, removes its lock, names what stays, the work directory with
# rmdir's own words too, and the run fails, though the commands are linked: never "it holds
# what this script did not put there". After an error or a signal, the status of that one is
# kept (130; SIGTERM set to its default by GNU env, else in the state this run was started
# with: ignored on entry, the rename's failure, 1), and the link not yet renamed that rm
# leaves is named too.
run cleanup-rm-fails "$url/good" PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL='*/.install.*/SHA256SUMS'
cleanup_linked=0
! linked "$dir" "v$version" || cleanup_linked=1
check cleanup-rm-fails "failed (exit $rc) though the commands are linked ($cleanup_linked): SHA256SUMS and the work directory named, the lock removed" \
    sh -c "[ '$rc' = 1 ] && [ '$cleanup_linked' = 1 ] && grep -qF 'error: the clean-up could not remove:' '$tmp/cleanup-rm-fails.log' && grep -q '^  $ldir/\.install\.[0-9]*/SHA256SUMS\$' '$tmp/cleanup-rm-fails.log' && grep -q '^  $ldir/\.install\.[0-9]* (.*rmdir: ' '$tmp/cleanup-rm-fails.log' && ! grep -qF 'did not put there' '$tmp/cleanup-rm-fails.log' && [ ! -e '$home/.local/$lockname' ] && [ -f '$ldir'/.install.*/SHA256SUMS ]"
[ "$rc" = 1 ] || sed 's/^/      /' "$tmp/cleanup-rm-fails.log"
rm -f "$ldir"/.install.*/SHA256SUMS
rmdir "$ldir"/.install.* 2>/dev/null || true
# The same for a file the run extracted there (NOTICE, in the directory of the archive):
# named by its own path, with the two directories that stay for it.
run cleanup-rm-fails "$url/good" PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_FAIL="*/.install.*/x0ne-engine-$target/NOTICE"
check cleanup-rm-fails "failed (exit $rc): the extracted file rm left is named, and the two directories that hold it; the lock removed" \
    sh -c "[ '$rc' = 1 ] && grep -q '^  $ldir/\.install\.[0-9]*/x0ne-engine-$target/NOTICE\$' '$tmp/cleanup-rm-fails.log' && grep -q '^  $ldir/\.install\.[0-9]*/x0ne-engine-$target (.*rmdir: ' '$tmp/cleanup-rm-fails.log' && grep -q '^  $ldir/\.install\.[0-9]* (.*rmdir: ' '$tmp/cleanup-rm-fails.log' && [ ! -e '$home/.local/$lockname' ]"
rm -f "$ldir"/.install.*/"x0ne-engine-$target"/NOTICE
rmdir "$ldir"/.install.*/"x0ne-engine-$target" "$ldir"/.install.* 2>/dev/null || true
SH="$tmp/sigsh/sh"
run cleanup-rm-fails "$url/good2" PATH="$tmp/fakemv:$tmp/fakerm:$tmp/nogh" FAKE_MV=term FAKE_RM_FAIL='*/.x0ne-new.*' FAKE_SIG="${sig_forced:+TERM}" FAKE_SIG_STATE=default
SH='sh'
expect_signal term "${sig_forced:+default}"
check cleanup-rm-fails "SIGTERM sent at a rename, the link not yet renamed left by rm: named, the lock removed; the exit status ($rc) is $e_why" \
    sh -c "[ '$rc' = '$e_rc' ] && grep -qF 'error: the clean-up could not remove:' '$tmp/cleanup-rm-fails.log' && grep -q '^  $ldir/v$version/\.x0ne-new\.[0-9]*\$' '$tmp/cleanup-rm-fails.log' && [ ! -e '$home/.local/$lockname' ]"
rm -f "$ldir/v$version"/.x0ne-new.*
# A lock that rmdir leaves at the end (a fake rmdir): the run says so, names it, and fails,
# an install whose commands are linked too (the next run would be refused); the status of
# an error that came first is kept (130, a SIGTERM during a rename, as above). An uninstall does not
# take it for a file of the user's: ~/.local/lib/x0ne is removed, and the lock named, exit 1.
run unlock-fails "$url/good" PATH="$tmp/fakerm:$tmp/nogh" FAKE_RMDIR_FAIL='*.lock'
lk="$home/.local/$lockname"
unlock_installed=1
for l in $links; do [ "$(readlink "$dir/$l" 2>/dev/null)" = "../lib/x0ne/v$version/$l" ] || unlock_installed=0; done
check unlock-fails "failed (exit $rc), the commands linked ($unlock_installed): the lock that stays is named" \
    sh -c "[ '$rc' = 1 ] && [ '$unlock_installed' = 1 ] && grep -qF 'error: the clean-up could not remove:' '$tmp/unlock-fails.log' && grep -qF '  $lk (rmdir: TEST: cannot remove' '$tmp/unlock-fails.log' && grep -qF 'the lock, and no install or uninstall runs while it is there' '$tmp/unlock-fails.log' && [ -d '$lk' ]"
[ "$rc" = 1 ] || sed 's/^/      /' "$tmp/unlock-fails.log"
run unlock-fails "$url/good2" PATH="$tmp/fakemv:$tmp/fakerm:$tmp/nogh" FAKE_MV=term FAKE_RMDIR_FAIL='*.lock'
check unlock-fails "refused as before by the lock it left (exit $rc)" sh -c "[ '$rc' = 1 ] && grep -qF '$lk is there' '$tmp/unlock-fails.log'"
rmdir "$lk" 2>/dev/null || true
SH="$tmp/sigsh/sh"
run unlock-fails "$url/good" PATH="$tmp/fakemv:$tmp/fakerm:$tmp/nogh" FAKE_MV=term FAKE_RMDIR_FAIL='*.lock' FAKE_SIG="${sig_forced:+TERM}" FAKE_SIG_STATE=default
SH='sh'
expect_signal term "${sig_forced:+default}"
check unlock-fails "SIGTERM sent at a rename, the lock left by rmdir: named; the exit status ($rc) is $e_why" \
    sh -c "[ '$rc' = '$e_rc' ] && grep -qF '  $lk (rmdir: TEST: cannot remove' '$tmp/unlock-fails.log' && [ -d '$lk' ]"
rmdir "$lk" 2>/dev/null || true
uninstall_run unlock-fails PATH="$tmp/fakerm:$tmp/nogh" FAKE_RMDIR_FAIL='*.lock'
check unlock-fails "--uninstall failed (exit $rc), the lock named; the commands, v$version and ~/.local/lib/x0ne removed, not kept for the lock" \
    sh -c "[ '$rc' = 1 ] && grep -qF '  $lk (rmdir: TEST: cannot remove' '$tmp/unlock-fails.uninstall.log' && ! grep -q '^Kept /' '$tmp/unlock-fails.uninstall.log' && [ ! -e '$ldir' ] && [ ! -L '$dir/x0ne' ] && [ -d '$lk' ]"
rmdir "$lk" 2>/dev/null || true
# A signal as soon as mkdir made the lock, before the script noted its name (a fake mkdir
# sends it: SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGPIPE): none is taken there, the run goes on,
# and no lock is left, by an install and by --uninstall. A signal during the clean-up (a fake
# rm sends it as the work directory is emptied): the clean-up ends all the same, the work
# directory and the lock removed.
for sig in TERM INT HUP QUIT PIPE; do
    SH="$tmp/pidsh/sh"
    try "lock-$sig" installed "Linked $tmp/home-lock-$sig/.local/bin/x0ne -> " "$url/good" PATH="$tmp/fakelock:$tmp/nogh" FAKE_MKDIR_TERM='*.lock' FAKE_SIGNAL="$sig" FAKE_PID_FILE="$tmp/lock.pid"
    SH='sh'
    rc=0
    env PATH="$tmp/fakelock:$tmp/nogh" HOME="$home" FAKE_MKDIR_TERM='*.lock' FAKE_SIGNAL="$sig" FAKE_PID_FILE="$tmp/lock.pid" \
        "$tmp/pidsh/sh" "$installer" --uninstall >"$tmp/lock-$sig.uninstall.log" 2>&1 || rc=$?
    check "lock-$sig" "--uninstall alike: exit $rc, the commands and ~/.local/lib/x0ne removed, no lock left" \
        sh -c "[ '$rc' = 0 ] && [ ! -e '$ldir' ] && [ ! -L '$dir/x0ne' ] && [ ! -e '$home/.local/$lockname' ]"
    try "cleanup-$sig" installed "Linked $tmp/home-cleanup-$sig/.local/bin/x0ne -> " "$url/good" PATH="$tmp/fakerm:$tmp/nogh" FAKE_RM_TERM='*/.install.*/names' FAKE_SIGNAL="$sig"
done
# Two installs of two versions at once, the first held between its first command's link and
# its second (a fake mv waits there): the second is refused by the lock, not let in to
# switch the three commands between two links of the first; the first then ends, and each
# of the three commands is a link to its own version, its text read whole (linked), and
# leads to a program.
h="$tmp/home-two-versions"
(umask 022 && mkdir -p "$h/.local/lib/x0ne" "$h/.local/bin")
(
    t_rc=0
    env PATH="$tmp/fakemv:$tmp/nogh" HOME="$h" X0NE_ENGINE_RELEASES_URL="$url/good" CURL_CA_BUNDLE="$tmp/cert.pem" \
        FAKE_MV=hold FAKE_MV_GO="$tmp/two-versions.go" sh "$installer" --version 0.0.1-test >"$tmp/two-versions-1.log" 2>&1 || t_rc=$?
    echo "$t_rc" >"$tmp/two-versions-1.rc"
) &
two=$!
i=0
while ! grep -q "^Linked $h/.local/bin/x0ne -> " "$tmp/two-versions-1.log" 2>/dev/null && [ "$i" -lt 300 ]; do
    sleep 0.1
    i=$((i + 1))
done
run two-versions "$url/good"
: >"$tmp/two-versions.go"
wait "$two" || true
two_links=1 two_seen=
linked "$h/.local/bin" v0.0.1-test || two_links=0
for l in $links; do two_seen="$two_seen $l -> $(readlink "$h/.local/bin/$l" 2>/dev/null || echo 'no link');"; done
if [ "$(cat "$tmp/two-versions-1.rc")" = 0 ] && [ "$rc" != 0 ] && [ "$two_links" = 1 ] && ! left "$h" &&
    grep -qF "$h/.local/$lockname is there: another install or uninstall is at work" "$tmp/two-versions.log"; then
    ok "two-versions: the second install refused by the lock (exit $rc) while the first was between two links; each of the three commands leads to v0.0.1-test"
else
    ko "two-versions: the first exit $(cat "$tmp/two-versions-1.rc"), the second exit $rc; the commands:$two_seen"
    sed 's/^/      /' "$tmp/two-versions-1.log" "$tmp/two-versions.log"
fi
# An install beside an uninstall. The lock is taken before ~/.local/lib/x0ne and ~/.local/bin
# are looked at, by both: what one of them saw there is never changed under it by the other.
# First, ~/.local/bin there and ~/.local/lib/x0ne not: the uninstall is held as it reads
# ~/.local/bin (a fake ls waits there), an install runs, then the uninstall goes on. The
# install is refused by the lock the uninstall holds: never an install that ends well and
# whose commands the uninstall, which saw no ~/.local/lib/x0ne, then removes.
# race <label> <VAR=value ...>: --uninstall with those variables and the fakes of the lock,
# in the background, until it waits; then an install in that HOME (run: $rc, the log); then
# the uninstall let go, its exit status in $race_rc.
race() {
    r_label=$1
    shift
    (
        t_rc=0
        env PATH="$tmp/fakelock:$tmp/nogh" HOME="$tmp/home-$r_label" FAKE_HOLD_GO="$tmp/$r_label.go" "$@" \
            sh "$installer" --uninstall >"$tmp/$r_label.uninstall.log" 2>&1 || t_rc=$?
        echo "$t_rc" >"$tmp/$r_label.uninstall.rc"
    ) &
    r_pid=$!
    i=0
    while [ ! -e "$tmp/$r_label.go.at" ] && [ "$i" -lt 300 ]; do
        sleep 0.1
        i=$((i + 1))
    done
    r_held=0
    [ ! -e "$tmp/$r_label.go.at" ] || r_held=1
    run "$r_label" "$url/good"
    : >"$tmp/$r_label.go"
    wait "$r_pid" || true
    race_rc=$(cat "$tmp/$r_label.uninstall.rc")
    r_links=0
    for l in $links; do [ ! -L "$dir/$l" ] || r_links=$((r_links + 1)); done
    r_files=0
    for f in $bins $docs; do [ ! -f "$ldir/v$version/$f" ] || r_files=$((r_files + 1)); done
}
(umask 022 && mkdir -p "$tmp/home-race-bin/.local/bin")
race race-bin FAKE_LS_HOLD="$tmp/home-race-bin/.local/bin"
if [ "$r_held" = 1 ] && [ "$race_rc" = 0 ] && [ "$rc" != 0 ] && [ "$r_links" = 0 ] && [ "$r_files" = 0 ] && ! left "$home" &&
    grep -qF "$home/.local/$lockname is there: another install or uninstall is at work" "$tmp/race-bin.log"; then
    ok "race-bin: an uninstall held as it reads ~/.local/bin: the install beside it is refused by the lock (exit $rc), nothing installed; the uninstall ends (exit 0)"
else
    ko "race-bin: held $r_held, the uninstall exit $race_rc, the install exit $rc; then $r_links of the 3 commands and $r_files of the 8 files there (expected: the install refused by the lock)"
    sed 's/^/      /' "$tmp/race-bin.uninstall.log" "$tmp/race-bin.log"
fi
# Then ~/.local/lib/x0ne there and ~/.local/bin not: the uninstall is held just before it
# makes its lock (a fake mkdir waits there), an install runs to its end, then the uninstall
# goes on. It looks at the two directories under its lock, after the install: the commands
# and the release are removed together, never the release alone under commands that would
# lead nowhere.
(umask 022 && mkdir -p "$tmp/home-race-lib/.local/lib/x0ne")
race race-lib FAKE_MKDIR_HOLD='*.lock'
if [ "$r_held" = 1 ] && [ "$race_rc" = 0 ] && [ "$rc" = 0 ] && [ "$r_links" = 0 ] && [ "$r_files" = 0 ] && [ ! -e "$ldir" ] && ! left "$home"; then
    ok "race-lib: an uninstall held before its lock: the install beside it ends (exit 0), then the uninstall removes its commands and its release together (exit 0)"
else
    ko "race-lib: held $r_held, the uninstall exit $race_rc, the install exit $rc; then $r_links of the 3 commands and $r_files of the 8 files there (expected none of either)"
    sed 's/^/      /' "$tmp/race-lib.uninstall.log" "$tmp/race-lib.log"
fi
# The same with neither directory there, ~/.local alone: nothing is looked at before the
# lock, so the uninstall that comes after the install removes all of it, not the commands
# alone on the word of a ~/.local/lib/x0ne it saw missing.
(umask 022 && mkdir -p "$tmp/home-race-local/.local")
race race-local FAKE_MKDIR_HOLD='*.lock'
if [ "$r_held" = 1 ] && [ "$race_rc" = 0 ] && [ "$rc" = 0 ] && [ "$r_links" = 0 ] && [ "$r_files" = 0 ] && [ ! -e "$ldir" ] && ! left "$home"; then
    ok "race-local: an uninstall held before its lock, ~/.local alone there: the install beside it ends (exit 0), then the uninstall removes its commands and its release together (exit 0)"
else
    ko "race-local: held $r_held, the uninstall exit $race_rc, the install exit $rc; then $r_links of the 3 commands and $r_files of the 8 files there (expected none of either)"
    sed 's/^/      /' "$tmp/race-local.uninstall.log" "$tmp/race-local.log"
fi

# ── docs/install.md: the .deb steps and "Verify a release by hand", replayed ─────────
releases="https://github.com/$repo/releases"
# at_tmp <block> <dir>: the block, its one mktemp, of a name under /tmp (mktemp /tmp/x0ne...
# or mktemp -d /tmp/x0ne...: TMPDIR not read), made under <dir> instead; false when the block
# has not one mktemp, or not of that form.
at_tmp() {
    [ "$(grep -c 'mktemp' "$1")" = 1 ] && [ "$(grep -c 'mktemp \(-d \)\{0,1\}/tmp/x0ne' "$1")" = 1 ] &&
        sed "s|mktemp \(-d \)\{0,1\}/tmp/x0ne|mktemp \1$2/x0ne|" "$1"
}
# A head or an awk that prints the right line, then fails (head -c, which caps a download
# of these blocks, is the real one).
for t in head awk; do
    mkdir "$tmp/bad$t"
    # shellcheck disable=SC2016 # the text of the fake
    printf '#!/bin/sh\n# TEST fake %s: the real one, then exit 1 (but head -c).\n"%s" "$@" || exit\n[ "%s:${1:-}" != head:-c ] || exit 0\nexit 1\n' "$t" "$(command -v "$t")" "$t" >"$tmp/bad$t/$t"
    chmod 0755 "$tmp/bad$t/$t"
done
if [ "$readme_blocks" = 1 ]; then
    for b in deb hand; do
        if [ "$(grep -cF -e "echo '$allowed' > allowed_signers" "$tmp/$b.block")" = 1 ] &&
            grep -qF -e "tag=v$version" "$tmp/$b.block" && grep -qF -e "url=$releases/download/" "$tmp/$b.block"; then
            ok "docs/install.md, $b block: install.sh's release key, tag v$version, $releases"
        else
            ko "docs/install.md, $b block: not install.sh's ALLOWED_SIGNER, or not tag=v$version, or not url=$releases/download/"
        fi
    done
    deb_sha=$(sha "$goodrel/x0ne-engine_amd64.deb")
    # replay <label> <deb|hand> <site> <passes|stops|stops-early> [VAR=value ...]: the block with
    # sh and bash, its URL on <site> of the test server, the TEST key in place of the release key,
    # its directory made under $tmp (at_tmp), TMPDIR a directory that must stay empty. deb
    # passes: the fake sudo got "dpkg -i ./x0ne-engine_amd64.deb", the good .deb in the directory
    # it ran in, requested last; it stops: exit not 0 and no sudo at all; stops-early: so, and
    # the .deb or the asset was never requested.
    replay() {
        label=$1 kind=$2 site=$3 want=$4
        shift 4
        sed -e "s|$releases|$url/$site|g" -e "s|$real_key|$test_key|g" "$tmp/$kind.block" >"$tmp/$label.sh"
        if grep -q 'github\.com' "$tmp/$label.sh"; then
            ko "$label: the replayed block still names github.com"
            return
        fi
        file=$asset
        [ "$kind" = hand ] || file=x0ne-engine_amd64.deb
        for shell in $shells; do
            log="$tmp/$label.$shell.log" sudolog="$tmp/$label.$shell.sudo"
            mkdir -p "$tmp/rtmp-$label-$shell" "$tmp/rtrap-$label-$shell"
            if ! at_tmp "$tmp/$label.sh" "$tmp/rtmp-$label-$shell" >"$tmp/$label.$shell.sh"; then
                ko "$label ($shell): the block has not one mktemp of a name under /tmp (mktemp -d /tmp/x0ne.XXXXXXXXXX)"
                continue
            fi
            : >"$tmp/requests"
            rc=0
            env PATH="$tmp/sudo:$tmp/nogh" CURL_CA_BUNDLE="$tmp/cert.pem" TMPDIR="$tmp/rtrap-$label-$shell" \
                FAKE_SUDO_LOG="$sudolog" "$@" "$shell" "$tmp/$label.$shell.sh" >"$log" 2>&1 || rc=$?
            passed=0
            if [ "$kind" = deb ]; then
                grep -q "^dpkg -i ./x0ne-engine_amd64.deb sha256=$deb_sha\$" "$sudolog" 2>/dev/null && passed=1
            else
                grep -q "^verified: .*/$asset\$" "$log" && passed=1
            fi
            fetched=none
            grep -qF -e "/$file" "$tmp/requests" && fetched=yes
            [ "$(tail -n 1 "$tmp/requests")" = "https /$site/download/v$version/$file" ] && fetched=last
            # shellcheck disable=SC2012 # names this script shows, not parses
            if [ -n "$(ls -A "$tmp/rtrap-$label-$shell")" ]; then
                ko "$label ($shell): something was made in TMPDIR: $(ls -A "$tmp/rtrap-$label-$shell" | tr '\n' ' ')"
            elif [ "$want:$rc:$passed:$fetched" = passes:0:1:last ]; then
                ok "$label ($shell): passed, $file requested last, $(tail -n 1 "$log" | cut -c1-70)"
            elif [ "$want" != passes ] && [ "$rc" != 0 ] && [ "$passed" = 0 ] && [ ! -s "$sudolog" ] &&
                { [ "$want" = stops ] || [ "$fetched" = none ]; }; then
                ok "$label ($shell): stopped (exit $rc), $file requested: $fetched, $(grep -v '^ *$' "$log" | tail -n 1 | cut -c1-70)"
            else
                ko "$label ($shell): exit $rc, $file requested: $fetched, expected it $want"
                sed 's/^/      /' "$log"
            fi
        done
    }
    replay readme-deb deb good passes
    replay readme-deb-sig-missing deb nosig stops-early
    replay readme-deb-sums-replaced deb forged stops-early
    replay readme-deb-other-key deb otherkey stops-early
    replay readme-deb-other-release deb replay stops-early
    replay readme-deb-tampered deb debtampered stops
    replay readme-deb-unlisted deb debunlisted stops-early
    replay readme-deb-missing deb debmissing stops
    # SHA256SUMS answered with no size announced and no end: cut at the size the block gives
    # (curl from 8.4.0 stops there by itself; before, head -c does), refused by the signature.
    replay readme-deb-endless-sums deb endless-sums stops-early
    replay readme-deb-no-ssh-keygen deb good stops-early PATH="$tmp/sudo:$tmp/nossh"
    replay readme-deb-head-fails deb good stops-early PATH="$tmp/badhead:$tmp/sudo:$tmp/nogh"
    replay readme-deb-awk-fails deb good stops-early PATH="$tmp/badawk:$tmp/sudo:$tmp/nogh"
    replay readme-by-hand hand good passes
    replay readme-by-hand-sums-replaced hand forged stops-early
    replay readme-by-hand-other-release hand replay stops-early
    replay readme-by-hand-head-fails hand good stops-early PATH="$tmp/badhead:$tmp/nogh"
    replay readme-by-hand-awk-fails hand good stops-early PATH="$tmp/badawk:$tmp/nogh"
    # curl ends in error after every authentic byte came (a size announced 1000 bytes larger,
    # the file whole, the connection closed: curl exit 18), at each download of the two
    # blocks: the signature and the SHA-256 would verify, and the block must stop all the
    # same, there, status not 0, with its message and curl's status; nothing after it is
    # requested, and dpkg does not run.
    # over_stops <label> <deb|hand> <site> <stops|stops-early> <the file as the block names it>
    over_stops() {
        replay "$1" "$2" "$3" "$4"
        for shell in $shells; do
            check "$1 ($shell)" "it said the download of $5 failed, with curl's status (18)" \
                grep -qxF -e "the download of $5 failed (exit status 18)" "$tmp/$1.$shell.log"
        done
    }
    over_stops readme-deb-over-sums deb over-sums stops-early SHA256SUMS
    over_stops readme-deb-over-sig deb over-sig stops-early SHA256SUMS.sig
    over_stops readme-deb-over-deb deb over-deb stops x0ne-engine_amd64.deb
    over_stops readme-by-hand-over-sums hand over-sums stops-early SHA256SUMS
    over_stops readme-by-hand-over-sig hand over-sig stops-early SHA256SUMS.sig
    over_stops readme-by-hand-over-asset hand over-asset stops "$asset"
    # A file that reaches the size the block gives it is refused: it may have been cut there,
    # and SHA256SUMS.sig cut after a good signature verifies (atsize-sig serves one). The
    # block stops there, says so, and requests nothing after.
    for b in deb hand; do
        replay "readme-$b-sig-at-size" "$b" atsize-sig stops-early
        for shell in $shells; do
            check "readme-$b-sig-at-size ($shell)" "it said the download of SHA256SUMS.sig reached its size" \
                grep -qxF -e "the download of SHA256SUMS.sig reached its size (65536 bytes)" "$tmp/readme-$b-sig-at-size.$shell.log"
        done
    done
    # Each download of the two blocks gives curl's exit status a way of its own, as those of
    # the block the page leads with: written to descriptor 3 once curl has ended, read from
    # there into rc, apart from the bytes, which go through head -c to the file; the line
    # after it stops the block, with a message, unless rc is 0.
    for b in deb hand; do
        # shellcheck disable=SC2016 # the literal text of the block
        check "docs/install.md, $b block" "each of its two download lines writes curl's status to descriptor 3 and reads it into rc, head's status the assignment's; the line after it stops the block unless rc is 0" awk '
            /(^|[^A-Za-z0-9_.-])curl / {
                n++
                if ($0 !~ /^ *rc=[$][(][{] [{] s=0; curl -q .* "[$]url\/[^"]*" [|][|] s=[$][?]; echo "[$]s" >&3; [}] [|] head -c [0-9]+ > [^ ;]+; [}] 3>&1[)]$/) bad = 1
                want = NR + 1
                next
            }
            NR == want { if ($0 ~ /^ *test "[$]rc" = 0 [|][|] [{] echo "[^"]*" >&2; exit 1; [}]$/) stops++ }
            END { exit !(n == 2 && stops == 2 && !bad) }' "$tmp/$b.block"
        check "docs/install.md, $b block" "each of its two download lines is followed, after the line that reads rc, by one that stops the block unless the file is smaller than the size its head -c was given" sized "$tmp/$b.block" 2
    done
fi
# The sh blocks of the README and of docs/install.md install nothing by hand: none extracts
# an archive, copies or moves a file, or enters a directory named in the text (a name a
# reader must replace, and that may be there already, another's): the client goes where
# install.sh puts it, or where the Debian package does. And each curl of theirs reads no
# configuration file: -q, its first argument (a .curlrc could make it skip the certificate
# check, or write elsewhere).
# all_blocks <file>: the lines of every sh block of <file>.
all_blocks() {
    awk '!inb && /^ *```sh$/ { inb = 1; next } inb && /^ *```$/ { inb = 0; next } inb' "$1"
}
for f in README.md docs/install.md; do
    all_blocks "$root/$f" >"$tmp/blocks.txt"
    v=$(grep -nE '^ *(cp|mv|install|ln|tar) |^ *cd +[^"]|dest=' "$tmp/blocks.txt" || true)
    if [ -s "$tmp/blocks.txt" ] && [ -z "$v" ]; then
        ok "$f: no sh block extracts, copies or moves a file, or enters a directory named in the text"
    else
        ko "$f: a sh block extracts, copies or moves a file, or enters a directory named in the text (or there is no sh block): $(printf '%s' "$v" | head -n 3 | tr '\n' ' ')"
    fi
    v=$(grep -nE '(^|[^A-Za-z0-9_.-])curl( |$)' "$tmp/blocks.txt" | grep -vE '(^|[^A-Za-z0-9_.-])curl -q ' || true)
    if grep -qE '(^|[^A-Za-z0-9_.-])curl -q ' "$tmp/blocks.txt" && [ -z "$v" ]; then
        ok "$f: each curl of its sh blocks starts with -q"
    else
        ko "$f: a curl of a sh block does not start with -q: $(printf '%s' "$v" | head -n 3 | cut -c1-80 | tr '\n' ' ')"
    fi
    # Each is held to https, to a size and to a time; and each download of a block that
    # verifies what it downloads (from "$url/") goes through head -c of that same size, which
    # holds whatever curl's version (before 8.4.0, --max-filesize does not stop a transfer of
    # no announced size).
    v=$(grep -nE '(^|[^A-Za-z0-9_.-])curl ' "$tmp/blocks.txt" | grep -vE -- " --proto '=https' .* --max-filesize [0-9]+ --max-time [0-9]+ " || true)
    # shellcheck disable=SC2016 # the text of the blocks
    w=$(grep -F -e '"$url/' "$tmp/blocks.txt" | grep -F -e 'curl ' | awk '{
        n = ""; h = ""
        for (i = 1; i < NF; i++) { if ($i == "--max-filesize") n = $(i + 1); if ($i == "head" && $(i + 1) == "-c") h = $(i + 2) }
        if (n == "" || n != h || $0 !~ /"[$]url\/[^"]*"( [|][|] s=[$][?]; echo "[$]s" >&3; [}])? \| head -c [0-9]+ > /) print }' || true)
    if [ -z "$v" ] && [ -z "$w" ]; then
        ok "$f: each curl of its sh blocks is held to https, a size and a time (--proto, --max-filesize, --max-time); each download that is then verified goes through head -c of that size"
    else
        ko "$f: a curl of a sh block without --proto '=https', --max-filesize and --max-time, or a download not through head -c of that size: $(printf '%s\n%s' "$v" "$w" | head -n 3 | cut -c1-120 | tr '\n' ' ')"
    fi
done

# docs/install.md, what an install made before 0.2.0-beta.9 left, removed by hand: each of the
# three commands of 0.2.0-beta.8 on the word of its own link (one of them may have been
# replaced since), never the three on the word of the first.
tr '\n' ' ' <"$root/docs/install.md" | tr -s ' ' >"$tmp/install-md.txt"
doc_good=1
for l in $links; do
    grep -qF -e "when \`ls -l ~/.local/bin/$l\` shows \`-> ../lib/x0ne/bin/$l\`: \`rm ~/.local/bin/$l\`" "$tmp/install-md.txt" || doc_good=0
done
! grep -qF -e 'rm ~/.local/bin/x0ne ~/.local/bin/x0ne-engine ~/.local/bin/x0ne-engine-proxy' "$tmp/install-md.txt" || doc_good=0
if [ "$doc_good" = 1 ]; then
    ok "docs/install.md: each command of 0.2.0-beta.8 is removed when its own link shows ../lib/x0ne/bin/<its name>; no rm of the three at once"
else
    ko "docs/install.md: the three commands of 0.2.0-beta.8 are not each removed on the word of their own link (\`ls -l ~/.local/bin/<name>\` shows \`-> ../lib/x0ne/bin/<name>\`: \`rm ~/.local/bin/<name>\`)"
fi
# docs/install.md says what install.sh does at its lock: the name install.sh gives it, the
# command that removes one a killed run left, what precedes it (the check of HOME and of
# ~/.local, whose chmod go-w stays), and that --uninstall takes no version. And its grammar of
# a version has the v that install.sh accepts first.
# shellcheck disable=SC2016 # the text of install.sh
lock_in_sh=$(sed -n 's|^    lock "\$H/\.local/\(.*\)"$|\1|p' "$under_test")
doc_good=1
# shellcheck disable=SC2016 # the words of the page
for want in "\`~/.local/$lockname\`" "\`rmdir ~/.local/$lockname\`" 'The lock comes after the checks of `HOME` and of `~/.local`' \
    'a `v` before it is accepted' 'takes no version: with `--version`' "\`$receipt\`" \
    'It goes by the receipts' 'is signed once and never signed again' 'is not read by `--uninstall`' \
    'the SHA-256 of the four binaries of v0.2.0-beta.8'; do
    grep -qF -e "$want" "$tmp/install-md.txt" || {
        doc_good=0
        echo "      docs/install.md has no: $want"
    }
done
if [ "$lock_in_sh" = "$lockname" ] && [ "$doc_good" = 1 ]; then
    ok "docs/install.md: the lock by the name install.sh gives it (~/.local/$lockname), the rmdir after a killed run, what precedes the lock, --uninstall without a version, the v before a version, the receipt by its name ($receipt), the release policy (a tag's list signed once), X0NE_ENGINE_VERSION not read by --uninstall, what removes an install made by 0.2.0-beta.8"
else
    ko "docs/install.md and install.sh on the lock (install.sh names it '${lock_in_sh:-nothing}', expected $lockname), or on a version"
fi

# ── docs/install.md: the block that verifies the installer, and the one-liner, replayed ──
# The block the page leads with checks the signed list and the script's SHA-256 before the
# script runs, and downloads it only once the list verifies. The one-liner fetches install.sh
# of the tag that install.sh's VERSION names, the release asset, never a branch, into a new
# file of its own (mktemp under /tmp, 0600), never into the current directory, and fails when
# curl is missing, the download fails or the file comes empty (a pipe into sh would exit 0).
readme=$root/docs/install.md
# shellcheck disable=SC2016 # the literal text of the block
if ! block "$readme" '&& sh "$f"' >"$tmp/oneliner.block" ||
    ! block "$readme" 'sha256sum -c install.sha256' >"$tmp/verifyfirst.block"; then
    ko "docs/install.md: no sh block with \"&& sh \"\$f\"\", or none with \"sha256sum -c install.sha256\""
else
    asset_url="$releases/download/v$version/install.sh"
    # The page leads with the block that verifies install.sh against the release key before
    # it runs; the one-line command comes after it, under the words that say what it trusts.
    f=docs/install.md
    tr '\n' ' ' <"$root/$f" | tr -s ' ' >"$tmp/flat.txt"
    # shellcheck disable=SC2016 # the text of the page
    if awk -v a='sha256sum -c install.sha256 sh install.sh )' -v b="This command trusts GitHub's HTTPS and not the release key" -v c='f=$(mktemp /tmp/x0ne-install.' '
        { i = index($0, a); j = index($0, b); k = index($0, c); exit !(i && j && k && i < j && j < k) }' "$tmp/flat.txt" &&
        ! grep -q '<details' "$root/$f"; then
        ok "$f: the block that verifies install.sh against the release key comes first, shown; the one-line command after it, said to trust GitHub's HTTPS and not the release key"
    else
        ko "$f: not the verified block first (shown, not folded), then \"This command trusts GitHub's HTTPS and not the release key\", then the one-line command"
    fi
    # The README: the same block, shown, and no other way to install in a block of its own: it
    # names the one-line command, where it is, and what it trusts.
    f=README.md
    tr '\n' ' ' <"$root/$f" | tr -s ' ' >"$tmp/flat.txt"
    if block "$root/$f" 'sha256sum -c install.sha256' | cmp -s - "$tmp/verifyfirst.block" && ! grep -q '<details' "$root/$f"; then
        ok "$f: the same block as docs/install.md's verifies install.sh first, shown"
    else
        ko "$f: its block that verifies install.sh is not docs/install.md's, or is folded"
    fi
    all_blocks "$root/$f" >"$tmp/blocks.txt"
    # shellcheck disable=SC2016 # the text of the page
    if [ "$(grep -cE '(^|[^A-Za-z0-9_.-])sh +("?[$]|install[.]sh)|[|] *(ba)?sh( |$)' "$tmp/blocks.txt")" = 1 ] &&
        grep -qF -e "[docs/install.md](docs/install.md) also has a one-line command without that check: it trusts GitHub's HTTPS and not the release key" "$tmp/flat.txt"; then
        ok "$f: its blocks run install.sh once, verified; the one-line command is named, with what it trusts, and is in docs/install.md"
    else
        ko "$f: a block runs an installer that the release key did not verify, or the one-line command is not said to be in docs/install.md and to trust GitHub's HTTPS and not the release key"
    fi
    # Its first command is one a reader can run without installing anything, near the top, and
    # its lines are read without scrolling sideways for long.
    first_at=$(grep -n -m 1 '^ *```sh$' "$root/$f" | cut -d : -f 1)
    first_is=$(awk '!inb && /^ *```sh$/ { inb = 1; next } inb && /^ *```$/ { exit } inb' "$root/$f")
    if [ "${first_at:-999}" -le 40 ] && [ "$(printf '%s\n' "$first_is" | wc -l)" -le 3 ] && [ "${first_is#*cargo test -p x0ne-sdk --test real_quote_2026_10_18}" != "$first_is" ]; then
        ok "$f: opens (line $first_at) on the check of a recorded proof, in at most three lines"
    else
        ko "$f: its first sh block (line ${first_at:-none}) is not the check of a recorded proof, in three lines at most, in its first 40 lines"
    fi
    long=$(awk 'length($0) > 300 { printf "%s ", FNR }' "$root/$f")
    if [ -z "$long" ]; then ok "$f: no line over 300 characters"; else ko "$f: over 300 characters: line ${long% }"; fi
    # Each download of that block gives curl's exit status a way of its own, as the one-line
    # command does: written to descriptor 3 once curl has ended (under set -e: s=0; curl ... ||
    # s=$?), read from there into rc, apart from the bytes, which go through head -c to the
    # file; head's status is the assignment's, which set -e stops at; and the next line stops
    # the block, with a message, unless rc is 0. A signature and a SHA-256 that verify say
    # what the bytes are, not that curl ended well.
    # shellcheck disable=SC2016 # the literal text of the block
    check readme-verify-first "each of its two download lines writes curl's status to descriptor 3 and reads it into rc, head's status the assignment's; the line after it stops the block unless rc is 0" awk '
        /(^|[^A-Za-z0-9_.-])curl / {
            n++
            if ($0 !~ /^ *rc=[$][(][{] [{] s=0; curl -q .* "[$]url\/[^"]*" [|][|] s=[$][?]; echo "[$]s" >&3; [}] [|] head -c [0-9]+ > [^ ;]+; [}] 3>&1[)]$/) bad = 1
            want = NR + 1
            next
        }
        NR == want { if ($0 ~ /^ *test "[$]rc" = 0 [|][|] [{] echo "[^"]*" >&2; exit 1; [}]$/) stops++ }
        END { exit !(n == 2 && stops == 2 && !bad) }' "$tmp/verifyfirst.block"
    # What curl receives goes through head -c of the size it is given (curl before 8.4.0
    # does not hold to --max-filesize on a size the server does not announce). curl's
    # status, which a pipe does not pass on, is written to descriptor 3 once curl has ended,
    # and read from there into rc: the bytes downloaded go to the file and nowhere else, so
    # nothing a server sends can stand for it. head's status is the pipeline's, so the
    # assignment's. The file is run only when curl's status is 0, when the file is smaller
    # than that size (one that reached it may have been cut there), and when its first line
    # is a script's.
    # shellcheck disable=SC2016 # the literal text of the block
    check readme-oneliner "what curl receives goes through head -c of the size given to --max-filesize; curl's status goes by descriptor 3 into rc, head's is the assignment's" sh -c \
        'n=$(sed -n "s/.* --max-filesize \([0-9]*\) .*/\1/p" "$1") && [ -n "$n" ] && grep -qF -e " && rc=\$({ { curl -q " "$1" && grep -qF -e "/install.sh; echo \"\$?\" >&3; } | head -c $n > \"\$f\"; } 3>&1) && " "$1"' sh "$tmp/oneliner.block"
    # shellcheck disable=SC2016 # the literal text of the block
    check readme-oneliner "it runs the file only if curl's status is 0, the file is smaller than that size, the head that reads its first line ended well (an assignment's status) and that line is #!/bin/sh" sh -c \
        'n=$(sed -n "s/.* --max-filesize \([0-9]*\) .*/\1/p" "$1") && [ -n "$n" ] && grep -qF -e "; } 3>&1) && [ \"\$rc\" = 0 ] && [ \"\$(wc -c < \"\$f\")\" -lt $n ] && l=\$(head -n 1 \"\$f\") && [ \"\$l\" = '"'"'#!/bin/sh'"'"' ] && sh \"\$f\"" "$1"' sh "$tmp/oneliner.block"
    check readme-oneliner "it fetches $asset_url, no branch" sh -c \
        "grep -qF -e '$asset_url' '$tmp/oneliner.block' && ! grep -qE 'raw[.]githubusercontent|/main/' '$tmp/oneliner.block'"
    if [ "$(grep -cF -e "echo '$allowed' > allowed_signers" "$tmp/verifyfirst.block")" = 1 ] &&
        grep -qF -e "tag=v$version" "$tmp/verifyfirst.block" && grep -qF -e "url=$releases/download/" "$tmp/verifyfirst.block"; then
        ok "docs/install.md, verify-first block: install.sh's release key, tag v$version, $releases"
    else
        ko "docs/install.md, verify-first block: not install.sh's ALLOWED_SIGNER, or not tag=v$version, or not url=$releases/download/"
    fi
    for f in README.md docs/install.md; do
        if grep -qF -e "$release_fp" "$root/$f"; then ok "$f names $release_fp"; else ko "$f does not name $release_fp"; fi
    done
    # readme_case <label> <oneliner|verifyfirst> <site> <installs|stops|stops-early|runs> [VAR=value ...]:
    # the block, its URL on <site>, the TEST key, its mktemp under $tmp (at_tmp), run in a new
    # directory with sh and bash, TMPDIR a directory that must stay empty. installs: exit 0,
    # the commands linked. stops: exit not 0, nothing linked. stops-early: so, and install.sh
    # never requested. runs (a control): exit 0, and the script that makes the canary ran.
    # In every other case, no refused install.sh ran (canary); the one-liner made one
    # file, of mode 0600. PLANT=1: the current directory holds x0ne-install.sh, a link to a file
    # elsewhere, which must stay as it was, and nothing else is made there.
    PLANT=
    readme_case() {
        label=$1 kind=$2 site=$3 want=$4
        shift 4
        sed -e "s|$releases|$url/$site|g" -e "s|$real_key|$test_key|g" "$tmp/$kind.block" >"$tmp/$label.sh"
        if grep -q 'github\.com' "$tmp/$label.sh"; then
            ko "$label: the replayed block still names github.com"
            return
        fi
        for shell in $shells; do
            run=$label.$shell
            mkdir -p "$tmp/rd-$run" "$tmp/rt-$run" "$tmp/rtrap-$run"
            mkdir -m 0755 "$tmp/home-$run"
            if ! at_tmp "$tmp/$label.sh" "$tmp/rt-$run" >"$tmp/$run.sh"; then
                ko "$label ($shell): the block has not one mktemp of a name under /tmp (mktemp [-d] /tmp/x0ne...)"
                continue
            fi
            if [ -n "$PLANT" ]; then
                echo victim >"$tmp/victim-$run"
                ln -s "$tmp/victim-$run" "$tmp/rd-$run/x0ne-install.sh"
            fi
            : >"$tmp/requests"
            rm -f "$tmp/canary-installer"
            rc=0
            (cd "$tmp/rd-$run" && env PATH="$tmp/nogh" HOME="$tmp/home-$run" TMPDIR="$tmp/rtrap-$run" \
                X0NE_ENGINE_RELEASES_URL="$url/$site" CURL_CA_BUNDLE="$tmp/cert.pem" "$@" "$shell" "$tmp/$run.sh") \
                >"$tmp/$run.log" 2>&1 || rc=$?
            cp "$tmp/requests" "$tmp/$run.requests"
            installed=no
            [ -L "$tmp/home-$run/.local/bin/x0ne-engine" ] && [ -x "$tmp/home-$run/.local/bin/x0ne-engine" ] && installed=yes
            asked=none
            grep -qF "/$site/download/v$version/install.sh" "$tmp/requests" && asked=yes
            good=0
            case "$want" in
                installs) [ "$rc" = 0 ] && [ "$installed" = yes ] && good=1 ;;
                stops) [ "$rc" != 0 ] && [ "$installed" = no ] && good=1 ;;
                stops-early) [ "$rc" != 0 ] && [ "$installed" = no ] && [ "$asked" = none ] && good=1 ;;
                runs) [ "$rc" = 0 ] && [ "$installed" = no ] && [ -e "$tmp/canary-installer" ] && good=1 ;;
            esac
            [ "$want" = runs ] || [ ! -e "$tmp/canary-installer" ] || good=0
            [ -z "$(ls -A "$tmp/rtrap-$run")" ] || good=0
            if [ "$kind" = oneliner ]; then
                # shellcheck disable=SC2012 # names this script expects
                [ "$(ls -A "$tmp/rt-$run" | wc -l | tr -d ' ')" = 1 ] && [ "$(mode "$tmp/rt-$run"/x0ne-install.*)" = -rw------- ] || good=0
            fi
            if [ -n "$PLANT" ]; then
                # shellcheck disable=SC2012 # names this script made
                [ "$(cat "$tmp/victim-$run")" = victim ] && [ "$(ls -A "$tmp/rd-$run")" = x0ne-install.sh ] || good=0
            fi
            # shellcheck disable=SC2012 # names this script shows, not parses
            if [ "$good" = 1 ]; then
                ok "$label ($shell): $want (exit $rc, install.sh requested: $asked), $(grep -v '^ *$' "$tmp/$run.log" | tail -n 1 | cut -c1-70)"
            else
                ko "$label ($shell): exit $rc, installed: $installed, install.sh requested: $asked, canary: $([ -e "$tmp/canary-installer" ] && echo yes || echo no), expected it $want; in TMPDIR: $(ls -A "$tmp/rtrap-$run" | tr '\n' ' '); made: $(ls -lA "$tmp/rt-$run" | awk 'NR > 1 { print $1, $NF }' | tr '\n' ' ')"
                sed 's/^/      /' "$tmp/$run.log"
            fi
        done
    }
    readme_case readme-oneliner oneliner good installs
    check readme-oneliner "install.sh, then SHA256SUMS, SHA256SUMS.sig and the two archives were requested" test \
        "$(cat "$tmp/requests")" = "$(printf 'https /good/download/v%s/%s\n' "$version" install.sh "$version" SHA256SUMS "$version" SHA256SUMS.sig "$version" "$asset" "$version" "$passet")"
    # The file it ran is the release's install.sh, byte for byte: nothing is added to it.
    for shell in $shells; do
        check "readme-oneliner ($shell)" "the file it kept and ran is the install.sh of the release, byte for byte" \
            sh -c 'cmp -s "$1"/x0ne-install.* "$2"' sh "$tmp/rt-readme-oneliner.$shell" "$goodrel/install.sh"
    done
    readme_case readme-oneliner-no-curl oneliner good stops-early PATH="$tmp/nocurl"
    readme_case readme-oneliner-404 oneliner nosums stops
    # An install.sh that comes empty (200, no byte): sh would read it and exit 0, nothing installed.
    readme_case readme-oneliner-empty oneliner emptyinst stops
    # An install.sh cut short (the size announced, half of it sent): curl fails, no last line
    # says the script came whole, and it is not run.
    readme_case readme-oneliner-cut oneliner cut stops
    # The same, of a script whose half that comes ends with the line ": whole", which an
    # earlier command took for the proof that curl had ended well: curl fails (18), and
    # nothing the bytes hold stands for its status.
    readme_case readme-oneliner-cut-whole oneliner cutwhole stops
    # A curl that fails once the bytes went out, a script whole that ends with that line: an
    # HTTP error (22), its time limit (28), the size (63). Not run, exit not 0. The control:
    # the same bytes from a curl that ends well are run, so what stops them is curl's status.
    evil_whole "$tmp/evil-whole.sh" 4096
    for e in 22 28 63; do
        readme_case "readme-oneliner-curl-$e" oneliner good stops PATH="$tmp/saycurl:$tmp/nogh" FAKE_CURL_BODY="$tmp/evil-whole.sh" FAKE_CURL_EXIT="$e"
    done
    readme_case readme-oneliner-curl-0 oneliner good runs PATH="$tmp/saycurl:$tmp/nogh" FAKE_CURL_BODY="$tmp/evil-whole.sh"
    # head fails after it copied the script whole, or cannot write it (no room left): not run.
    readme_case readme-oneliner-head-fails oneliner good stops PATH="$tmp/failhead:$tmp/saycurl:$tmp/nogh" FAKE_CURL_BODY="$tmp/evil-whole.sh"
    readme_case readme-oneliner-write-fails oneliner good stops PATH="$tmp/fullhead:$tmp/saycurl:$tmp/nogh" FAKE_CURL_BODY="$tmp/evil-whole.sh"
    # The head that reads the script's first line prints it, then fails (badhead: the real
    # one, then exit 1, but for head -c): what it printed would pass the comparison, its
    # status must not. The script, the good release's, is not run.
    readme_case readme-oneliner-first-line-head-fails oneliner good stops PATH="$tmp/badhead:$tmp/nogh"
    # A script past the size from a curl that ends well all the same (its last bytes were in
    # the pipe when head stopped): what head kept is cut at the size, at the end of a line
    # ": whole". Not run: a file that reached the size may have been cut there. One of the
    # size exactly is refused alike; one of 8 bytes less, whole, is run (the control).
    evil_whole "$tmp/evil-past.sh" $((1048576 + 4096))
    evil_whole "$tmp/evil-at.sh" 1048576
    evil_whole "$tmp/evil-under.sh" $((1048576 - 8))
    readme_case readme-oneliner-past-size oneliner good stops PATH="$tmp/saycurl:$tmp/nogh" FAKE_CURL_BODY="$tmp/evil-past.sh"
    readme_case readme-oneliner-at-size oneliner good stops PATH="$tmp/saycurl:$tmp/nogh" FAKE_CURL_BODY="$tmp/evil-at.sh"
    readme_case readme-oneliner-under-size oneliner good runs PATH="$tmp/saycurl:$tmp/nogh" FAKE_CURL_BODY="$tmp/evil-under.sh"
    # An install.sh answered with no size announced and no end: the file kept is no larger
    # than the size given, with this system's curl and with one that does not hold to
    # --max-filesize (as curl before 8.4.0), and it is not run.
    readme_case readme-oneliner-endless oneliner endless-inst stops
    readme_case readme-oneliner-endless-old-curl oneliner endless-inst stops PATH="$tmp/oldcurl:$tmp/nogh"
    # The same of an answer that is a script and goes on with the line ": whole": cut at the
    # size, it ends with that line, and it is not run.
    readme_case readme-oneliner-endless-whole oneliner endless-whole stops
    readme_case readme-oneliner-endless-whole-old-curl oneliner endless-whole stops PATH="$tmp/oldcurl:$tmp/nogh"
    for run in readme-oneliner-endless readme-oneliner-endless-old-curl readme-oneliner-endless-whole readme-oneliner-endless-whole-old-curl; do
        for shell in $shells; do
            e_size=$(cat "$tmp/rt-$run.$shell"/x0ne-install.* 2>/dev/null | wc -c | tr -d ' ')
            check "$run ($shell)" "the file it kept is $e_size bytes, 1048576 at most" test "$e_size" -le 1048576
        done
    done
    # A .curlrc that would write a trace of each transfer (in CURL_HOME, as the curlrc case's):
    # the one-liner's own curl reads none (-q, its first argument), as install.sh's.
    rm -f "$tmp/curlrc-trace"
    readme_case readme-oneliner-curlrc oneliner good installs CURL_HOME="$tmp/curlhome"
    check readme-oneliner-curlrc "no trace written: the one-liner's curl read no .curlrc" test ! -e "$tmp/curlrc-trace"
    # Run from a directory where x0ne-install.sh is a link to another file (or that another
    # account can write): the one-liner writes nothing there.
    PLANT=1
    readme_case readme-oneliner-planted oneliner good installs
    PLANT=
    readme_case readme-verify-first verifyfirst good installs
    check readme-verify-first "the list and its signature, then install.sh, then what install.sh asks" test \
        "$(cat "$tmp/requests")" = "$(printf 'https /good/download/v%s/%s\n' "$version" SHA256SUMS "$version" SHA256SUMS.sig "$version" install.sh "$version" SHA256SUMS "$version" SHA256SUMS.sig "$version" "$asset" "$version" "$passet")"
    readme_case readme-verify-first-sums-replaced verifyfirst forged stops-early
    readme_case readme-verify-first-other-key verifyfirst otherkey stops-early
    readme_case readme-verify-first-other-release verifyfirst replay stops-early
    readme_case readme-verify-first-installer-replaced verifyfirst insttampered stops
    readme_case readme-verify-first-head-fails verifyfirst good stops-early PATH="$tmp/badhead:$tmp/nogh"
    readme_case readme-verify-first-awk-fails verifyfirst good stops-early PATH="$tmp/badawk:$tmp/nogh"
    readme_case readme-verify-first-no-curl verifyfirst good stops-early PATH="$tmp/nocurl"
    readme_case readme-verify-first-sig-missing verifyfirst nosig stops-early
    # curl ends in error after every authentic byte came (a size announced 1000 bytes larger,
    # the file whole, the connection closed: curl exit 18), for each of the three downloads:
    # the signature and the SHA-256 would verify, and the block must stop all the same, there,
    # status not 0, with its message and curl's status; nothing after it is requested, and
    # install.sh, which would ask for the list again, does not run.
    over_asked() {
        o_want=$(for o_f in "$@"; do printf 'https /%s/download/v%s/%s\n' "$o_site" "$version" "$o_f"; done)
        for shell in $shells; do
            # shellcheck disable=SC2016 # the text that sh runs
            check "$o_label ($shell)" "it stopped at $o_file, said so with curl's status (18); requested: $* and nothing after" \
                sh -c '[ "$(cat "$1")" = "$2" ] && grep -qxF -e "the download of $3 failed (exit status 18)" "$4"' sh \
                "$tmp/$o_label.$shell.requests" "$o_want" "$o_file" "$tmp/$o_label.$shell.log"
        done
    }
    o_label=readme-verify-first-over-sums o_site=over-sums o_file=SHA256SUMS
    readme_case "$o_label" verifyfirst "$o_site" stops-early
    over_asked SHA256SUMS
    o_label=readme-verify-first-over-sig o_site=over-sig o_file=SHA256SUMS.sig
    readme_case "$o_label" verifyfirst "$o_site" stops-early
    over_asked SHA256SUMS SHA256SUMS.sig
    o_label=readme-verify-first-over-inst o_site=over-inst o_file=install.sh
    readme_case "$o_label" verifyfirst "$o_site" stops
    over_asked SHA256SUMS SHA256SUMS.sig install.sh
    # A file that reaches the size the block gives it is refused: it may have been cut there,
    # and SHA256SUMS.sig cut after a good signature verifies (atsize-sig serves one). The
    # block stops there, says so, and install.sh is never requested.
    readme_case readme-verify-first-sig-at-size verifyfirst atsize-sig stops-early
    for shell in $shells; do
        check "readme-verify-first-sig-at-size ($shell)" "it said the download of SHA256SUMS.sig reached its size" \
            grep -qxF -e "the download of SHA256SUMS.sig reached its size (65536 bytes)" "$tmp/readme-verify-first-sig-at-size.$shell.log"
    done
    check readme-verify-first "each of its two download lines is followed, after the line that reads rc, by one that stops the block unless the file is smaller than the size its head -c was given" sized "$tmp/verifyfirst.block" 2
    # head -c fails after it copied the file whole, at the first download or at install.sh's
    # alone (the size of that one), or cannot write (no room left): the block stops there.
    readme_case readme-verify-first-head-c-fails verifyfirst good stops-early PATH="$tmp/failhead:$tmp/nogh"
    readme_case readme-verify-first-head-c-fails-inst verifyfirst good stops PATH="$tmp/failhead:$tmp/nogh" FAKE_HEAD_C=1048576
    for shell in $shells; do
        check "readme-verify-first-head-c-fails-inst ($shell)" "install.sh was requested, and nothing after it: it did not run" test \
            "$(cat "$tmp/readme-verify-first-head-c-fails-inst.$shell.requests")" = "$(printf 'https /good/download/v%s/%s\n' "$version" SHA256SUMS "$version" SHA256SUMS.sig "$version" install.sh)"
    done
    readme_case readme-verify-first-write-fails verifyfirst good stops-early PATH="$tmp/fullhead:$tmp/nogh"
    # SHA256SUMS answered with no size announced and no end: the file the block keeps is no
    # larger than the size it gives (curl from 8.4.0 stops there; before, head -c does), the
    # signature refuses it, and install.sh is never requested.
    readme_case readme-verify-first-endless verifyfirst endless-sums stops-early
    for shell in $shells; do
        e_size=$(cat "$tmp/rt-readme-verify-first-endless.$shell"/x0ne.*/SHA256SUMS 2>/dev/null | wc -c | tr -d ' ')
        check "readme-verify-first-endless ($shell)" "the SHA256SUMS it kept is $e_size bytes, 65536 at most" test "$e_size" -le 65536
    done
fi

[ "$under_test" = "$root/install.sh" ] || echo "installer: tested $under_test (INSTALL_SH)"
if [ "$fail" = 0 ]; then echo "installer: $n ok"; else echo "installer: FAILED"; fi
exit "$fail"
