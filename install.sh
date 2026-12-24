#!/bin/sh
PATH=/usr/sbin:/usr/bin:/sbin:/bin
export PATH
unset TMPDIR CDPATH TAR_OPTIONS GZIP POSIXLY_CORRECT
# x0ne Engine installer, for Linux x86_64 with glibc. It downloads a release of
# x0ne-Engine, verifies it, puts its binaries in ~/.local/lib/x0ne/<tag>/ and
# the commands x0ne, x0ne-engine and x0ne-engine-proxy, links to them, in
# ~/.local/bin. There only: elsewhere, the Debian package (docs/install.md).
#
#   sh install.sh [--version VERSION] [--replace-x0ne] | --uninstall | --help
#
# This file is a release asset, listed in the release's signed SHA256SUMS: the
# README gives the commands that verify it against the release key before it
# runs, and, under them, the one line that trusts GitHub's HTTPS instead.
#
# It runs the programs of the four directories of line 2 only, and reads HOME,
# X0NE_ENGINE_VERSION and X0NE_ENGINE_RELEASES_URL (an https mirror): only
# HOME says where it writes. Line 4 unsets the variables that would change
# what tar, gzip and the GNU tools do with what it checks. A version is the
# name of a release, three numbers and what may follow - or +: any other
# word, an empty one too, is refused. HOME is resolved
# once, as the system resolves it (cd -P, pwd -P), and named by that path
# from then on. Every directory from / down to it must be root's or yours,
# with no write permission for its group or for others (root's sticky ones,
# as /tmp, excepted); HOME itself yours, with none. The four directories the
# install uses, ~/.local, ~/.local/lib, ~/.local/lib/x0ne and ~/.local/bin,
# and a release's own, must be yours, and directories, not links: one that
# its group or others can write is given chmod go-w (an ACL's grants are
# under the group bits too), which is said in one line, and read again. No
# member of a group is counted and no ACL read. No other account can then
# change what these paths name between a check and a use. What is missing
# under HOME is made, 0755, and checked before anything is made in it. What
# is at the names of the three commands in ~/.local/bin is replaced only when
# it is a link that an install of this script makes; anything else there, x0ne
# Harness 0.2.0's x0ne included, is refused before anything is written:
# --replace-x0ne replaces it, for the name x0ne alone, and nothing is asked.
# One install or uninstall at a time: once HOME and ~/.local passed, each
# takes ~/.local/.x0ne-install.lock, a directory that mkdir makes or fails
# at, and removes it when it ends, by a signal too (HUP, INT, QUIT, PIPE,
# TERM), short of being killed; none of them is taken while the lock, the work
# directory or a link is made and noted, nor during the clean-up. No
# pattern is expanded (set -f): what ~/.local/lib/x0ne holds is listed by
# ls, once, and a listing that fails stops the run. The
# install works in a directory of its own, made 0700 by mkdir (no -p) in
# ~/.local/lib/x0ne, under umask 077, known to the clean-up only once it is
# seen private, each file it writes there checked to be private too. Each
# download is one transfer (curl -q: no .curlrc; no URL pattern, no retry),
# capped in size (it reaches the disk through head -c) and in time (curl's
# limits, and timeout around curl). The signature of SHA256SUMS (ssh-keygen
# -Y verify, the release key below), then the archive's checksum, are
# verified before anything is extracted; the archive must hold its top
# directory and the eight regular files the release workflow packs, each
# once, and nothing else. Every program whose output decides a check has its
# status checked: none is lost in a pipeline. The new x0ne --version runs
# before anything is replaced, and the names of the commands are read again,
# as they were once the lock was held. Then a receipt, the SHA-256 and the name of
# each of the eight files and the text of the three links, and each of the
# eight files, get their names in ~/.local/lib/x0ne/<tag>/ by a hard link
# made there, renamed in that directory: never by a copy (no hard link
# crosses a mount point: refused); the x0ne now there runs again, from
# there; and each command's link, once it is seen to lead to its program,
# is put onto its name by one rename. A name that ls -ldn cannot examine is
# never taken for one that is not there: it stops the run. Nothing is
# removed but by its name: no rm -r, here or in --uninstall, which takes no
# --version (X0NE_ENGINE_VERSION is not read for it) and goes by the
# receipts: in each directory of ~/.local/lib/x0ne with the name of a
# release, held as the four above, it removes the files whose name and
# SHA-256 are a line of the receipt, then the commands that are links whose
# text is one, each only once the program it leads to is gone (a command
# whose program stays, stays with it, and is named), then the receipt and
# that directory if it holds nothing else (rmdir), and nothing else: what
# no receipt lists is kept, and named, a command too. An install made by 0.2.0-beta.8 (~/.local/lib/x0ne/bin) left
# no receipt: the SHA-256 of its four binaries and the text of its three
# links are written below, and it is removed by them, the same way. All of
# it is examined before anything is removed; what it set out to remove and
# could not is said, and it exits 1. The clean-up at the end removes what
# this run made, by name, and moves nothing; what it cannot remove,
# the lock too, is named, and makes a run that had not failed fail.

# -f: this script expands no pattern (what a directory holds is listed by ls,
# its status checked), so a shell option about patterns changes nothing here.
set -euf

REPO="x0ne-labs/x0ne-Engine"
# The release this file ships with; the release workflow refuses a tag that differs.
# GitHub's releases/latest skips pre-releases, and Engine releases are 0.2.0-beta.N.
VERSION="0.2.0-beta.10"
RELEASES_URL="${X0NE_ENGINE_RELEASES_URL:-https://github.com/${REPO}/releases}"
TOP="x0ne-engine-x86_64-unknown-linux-gnu"
ASSET="${TOP}.tar.gz"
# What the archive holds in TOP/, regular files all (release.yml, Package).
BINS="x0ne x0ne-engine x0ne-engine-cloud x0ne-engine-proxy"
DOCS="LICENSE LICENSING.md NOTICE THIRD_PARTY_LICENSES.html"
LINKS="x0ne x0ne-engine x0ne-engine-proxy"
# The receipt an install leaves in a release's directory: what --uninstall goes by.
RECEIPT=".x0ne-receipt"
# What stands for the receipt of an install made by 0.2.0-beta.8, which left
# none: the SHA-256 of the four binaries it put in ~/.local/lib/x0ne/bin (those
# of the archive of v0.2.0-beta.8, SHA-256 2ff442da...b0377725 in its SHA256SUMS,
# signed by the release key below), and the text of the three links it made.
BETA8="6ee56ee62bccf624f62158beb98e4615a7a8f95569679a6b8870eef150568010  x0ne
715b9b4a1ff0bd4cfc45c18babc6c951d00dbf5b2206c8b0e8a99880bee0b577  x0ne-engine
161cd6099bad0460e7ad296507dab70616c3b9a2fd09f706d6817fb536897d2b  x0ne-engine-cloud
300c3501d38a01fab123597c8a97b1fac37acb08ed341533887e3a91e22bc18b  x0ne-engine-proxy
../lib/x0ne/bin/x0ne
../lib/x0ne/bin/x0ne-engine
../lib/x0ne/bin/x0ne-engine-proxy"
# The most each download may be: SHA256SUMS and its signature were 775 and 314
# bytes in 0.2.0-beta.8, the archive 9,606,440: 128 MiB is 14 times that.
MAX_LIST_BYTES=65536
MAX_ARCHIVE_BYTES=134217728
# The time each download may take. Less than STALL_BYTES a second for
# STALL_SECONDS, or no connection in that time, is a stall: 1000 bytes a second
# is a seventh of a 56 kbit/s line. A list takes at most MAX_LIST_SECONDS (its
# cap takes 66 s at 1000 bytes a second), the archive MAX_ARCHIVE_SECONDS
# (0.2.0-beta.8's takes 23 minutes at 7000 bytes a second). timeout stops curl
# GRACE_SECONDS after that, and kills it GRACE_SECONDS later.
STALL_BYTES=1000
STALL_SECONDS=60
MAX_LIST_SECONDS=120
MAX_ARCHIVE_SECONDS=3600
GRACE_SECONDS=10
# The release key, the maintainer's SSH key (SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE).
# SHA256SUMS.sig is its signature of SHA256SUMS, namespace x0ne-engine-release.
# Written here only: no variable or option replaces it or skips the check.
SIGNER="dev@x0ne.co"
NAMESPACE="x0ne-engine-release"
ALLOWED_SIGNER='dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y'
# What an install says of an x0ne in ~/.local/bin that no install of Engine's put there.
OTHER_X0NE="x0ne Harness 0.2.0 installs a command of that name; from 0.2.1 its command is x0ne-code."
NOTHING="Nothing was installed."
ELSEWHERE="install elsewhere, with the Debian package (docs/install.md)"
NL='
'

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
  sh install.sh --replace-x0ne      replace another program's x0ne in ~/.local/bin,
                                    which an install refuses to do otherwise
  sh install.sh --uninstall         remove what this script installed, every version
  sh install.sh --help              this help

The binaries go to ~/.local/lib/x0ne/v<version>/; the commands x0ne,
x0ne-engine and x0ne-engine-proxy, links to them, to ~/.local/bin.
Elsewhere: the Debian package (docs/install.md).
Environment: X0NE_ENGINE_VERSION (default: ${VERSION}),
X0NE_ENGINE_RELEASES_URL (an https mirror; default: GitHub releases).
EOF
}

# need <program>...: each is in /usr/sbin, /usr/bin, /sbin or /bin.
need() {
    for tool; do
        command -v "$tool" >/dev/null 2>&1 ||
            die "$tool is required, in /usr/sbin, /usr/bin, /sbin or /bin (this script runs the programs of those directories only)"
    done
}

platform() {
    { os=$(uname -s) && cpu=$(uname -m); } || die "the platform could not be read (uname). ${NOTHING}"
    case "$os $cpu" in
        "Linux x86_64" | "Linux amd64") ;;
        *) die "unsupported platform: ${os} ${cpu} (releases are built for Linux x86_64 only; build from source: docs/running.md, Built from source)" ;;
    esac
    # Dynamic glibc binaries: without this loader (musl, as on Alpine) they cannot start.
    [ -e /lib64/ld-linux-x86-64.so.2 ] ||
        die "no glibc loader at /lib64/ld-linux-x86-64.so.2: the release binaries need glibc (musl systems such as Alpine are not supported)"
}

# ── Downloads ────────────────────────────────────────────────────────────────

# fetch <url> <file> <max bytes> <max seconds>: one transfer. curl reads no
# configuration file (-q, first), expands no pattern (--globoff), makes no
# second attempt, and fails on an HTTP error, on a URL or redirect that is not
# https, on a larger size announced (--max-filesize), and at its time limits
# (exit 28). It writes to descriptor 3, a pipe that head -c copies into <file>,
# <max bytes> and one byte at most: curl before 8.4.0 does not stop at the cap
# on a size not announced. Prints the last HTTP status, a space, curl's exit
# status; its own status is head's.
fetch() {
    {
        {
            f_rc=0
            timeout --foreground -k "$GRACE_SECONDS" "$(($4 + GRACE_SECONDS))" \
                curl -q --globoff --retry 0 --max-redirs 10 --proto '=https' --proto-redir '=https' --tlsv1.2 \
                --fail --silent --show-error --location --max-filesize "$3" \
                --connect-timeout "$STALL_SECONDS" --speed-limit "$STALL_BYTES" --speed-time "$STALL_SECONDS" \
                --max-time "$4" --write-out '%{http_code}' --output /dev/fd/3 "$1" 3>&1 >&4 4>&- || f_rc=$?
            printf ' %s' "$f_rc" >&4
        } | head -c "$(($3 + 1))" >"$2" 4>&-
    } 4>&1
}

# fetched <url> <file> <max bytes> <max seconds>: true once <file> holds the
# whole download, at most <max bytes>; else false, the HTTP status in $status
# (000: no response) and what happened in $why. <file> must be private; its
# size is read first: past the cap is refused, whatever curl says of the pipe
# closed under it.
fetched() {
    status=000
    if ! f_out=$(fetch "$1" "$2" "$3" "$4"); then
        why="what was received could not be written to $2 (head -c failed)"
        return 1
    fi
    rc=
    case $f_out in
        *" "*)
            rc=${f_out##* }
            status=${f_out% *}
            ;;
        *) status=$f_out ;;
    esac
    status=${status:-000}
    mine "$2"
    size=
    if f_size=$(wc -c <"$2"); then
        read -r size _ <<EOF
$f_size
EOF
    fi
    case $size in
        '' | *[!0123456789]*)
            why="the size of what was received could not be read (wc -c): refused before any use"
            return 1
            ;;
    esac
    if [ "$size" -gt "$3" ]; then
        why="larger than the cap of $3 bytes: stopped one byte past it, refused before any use (curl exit ${rc:-unknown})"
        return 1
    fi
    case $rc in
        0) return 0 ;;
        22) why="HTTP status ${status}" ;;
        63) why="larger than the cap of $3 bytes (curl exit 63): refused before any use" ;;
        18) why="the transfer ended before the size the server announced (curl exit 18, after HTTP status ${status})" ;;
        56) why="the connection broke during the transfer (curl exit 56, after HTTP status ${status})" ;;
        28) why="the transfer stalled (less than ${STALL_BYTES} bytes a second for ${STALL_SECONDS} seconds, or no connection in that time), or lasted more than the $4 seconds it may take (curl exit 28, after HTTP status ${status})" ;;
        124 | 137) why="curl did not stop within $(($4 + GRACE_SECONDS)) seconds, and timeout stopped it (exit ${rc})" ;;
        1) why="a URL or a redirect that is not https (curl exit 1)" ;;
        *) why="curl exit ${rc:-unknown}, HTTP status ${status}" ;;
    esac
    return 1
}

# ── Verification ─────────────────────────────────────────────────────────────

# tag_ok <name>: the name of a release, as this script installs them, and of
# nothing else in ~/.local/lib/x0ne: v, then three numbers, of digits alone,
# with a dot between; then nothing, or - or + and what follows, which ends
# with a letter or a digit. ASCII letters and digits, dots, plus and minus
# only, each listed (in bash a range follows the locale; measured with bash
# 5.2.37 under en_US.UTF-8, fr_FR.UTF-8 and C.UTF-8). It goes into a URL,
# names the directory an install fills, and is the one name --uninstall takes
# for a release's.
tag_ok() {
    case $1 in
        *[!0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.+-]* | *[.+-]) return 1 ;;
        v*) ;;
        *) return 1 ;;
    esac
    # The three numbers: what stands between the v and the first - or +.
    core=${1#v}
    core=${core%%[+-]*}
    case $core in
        *[!0123456789.]* | .* | *. | *..* | *.*.*.*) return 1 ;;
        *.*.*) return 0 ;;
    esac
    return 1
}

# resolve_tag: TAG, the release asked for: the value given (an empty one is
# no version: only a variable that is not set leaves the choice to VERSION).
resolve_tag() {
    TAG=${X0NE_ENGINE_VERSION-$VERSION}
    case $TAG in
        v*) ;;
        *) TAG=v$TAG ;;
    esac
    tag_ok "$TAG" ||
        die "invalid version: '${X0NE_ENGINE_VERSION-$VERSION}' (expected <number>.<number>.<number>, and what may follow - or +, as ${VERSION}). ${NOTHING}"
}

release_url() {
    printf '%s/download/%s/%s' "$RELEASES_URL" "$TAG" "$1"
}

# The checksum list and its signature come first: nothing else is fetched,
# read, extracted or run before the signature verifies.
download_sums() {
    say "Downloading $(release_url SHA256SUMS)"
    if ! fetched "$(release_url SHA256SUMS)" "${WORK}/SHA256SUMS" "$MAX_LIST_BYTES" "$MAX_LIST_SECONDS"; then
        if [ "$status" = 404 ]; then
            die "no SHA256SUMS for ${TAG}: this release is not published, or this version does not exist. ${NOTHING} Build from source instead: README.md in https://github.com/${REPO}"
        fi
        die "download of SHA256SUMS failed: ${why}. ${NOTHING}"
    fi
    if ! fetched "$(release_url SHA256SUMS.sig)" "${WORK}/SHA256SUMS.sig" "$MAX_LIST_BYTES" "$MAX_LIST_SECONDS"; then
        if [ "$status" = 404 ]; then
            die "no SHA256SUMS.sig for ${TAG}: refusing a release without the maintainer's signature. ${NOTHING} If ${TAG} should be signed, report it privately: https://github.com/${REPO}/security/advisories/new"
        fi
        die "download of SHA256SUMS.sig failed: ${why}. ${NOTHING}"
    fi
}

# The first line of the signed list names the release: an older list, signed
# too, served under this tag's URL is refused.
verify_signature() {
    printf '%s\n' "$ALLOWED_SIGNER" >"${WORK}/allowed_signers"
    mine "${WORK}/allowed_signers"
    if ! out=$(ssh-keygen -Y verify -f "${WORK}/allowed_signers" -I "$SIGNER" -n "$NAMESPACE" \
        -s "${WORK}/SHA256SUMS.sig" <"${WORK}/SHA256SUMS" 2>&1); then
        die "signature verification FAILED: SHA256SUMS of ${TAG} is not signed by the release key (${out:-no output}). ${NOTHING}"
    fi
    say "Signature verified: ${out}"
    first=$(awk 'NR == 1 { print; exit }' "${WORK}/SHA256SUMS") ||
        die "SHA256SUMS could not be read (awk). ${NOTHING}"
    [ "$first" = "# x0ne-Engine ${TAG}" ] ||
        die "the signed SHA256SUMS is not the list of ${TAG}: its first line is '${first}', not '# x0ne-Engine ${TAG}'. ${NOTHING}"
}

download_archive() {
    say "Downloading $(release_url "$ASSET")"
    if ! fetched "$(release_url "$ASSET")" "${WORK}/${ASSET}" "$MAX_ARCHIVE_BYTES" "$MAX_ARCHIVE_SECONDS"; then
        if [ "$status" = 404 ]; then
            die "no release archive for this platform in ${TAG}. ${NOTHING} Build from source instead: README.md in https://github.com/${REPO}"
        fi
        die "download of ${ASSET} failed: ${why}. ${NOTHING}"
    fi
}

verify_checksum() {
    expected=$(awk -v f="$ASSET" '$2 == f || $2 == "*" f { print $1 }' "${WORK}/SHA256SUMS") ||
        die "SHA256SUMS could not be read (awk). ${NOTHING}"
    [ -n "$expected" ] || die "${ASSET} is not listed in SHA256SUMS: refusing to install. ${NOTHING}"
    # From its input: sha256sum puts a \ before the sum of a name it escapes (a
    # \ or a line feed in HOME's path), which the list does not have.
    actual=$(sha256sum <"${WORK}/${ASSET}") || die "the SHA-256 of ${ASSET} could not be computed (sha256sum). ${NOTHING}"
    actual=${actual%% *}
    [ "$expected" = "$actual" ] ||
        die "checksum MISMATCH for ${ASSET}: expected ${expected}, got ${actual}. ${NOTHING}"
    say "Checksum verified (SHA-256)"
}

# unpack: the verified archive, listed before tar extracts it, each listing
# written to a file of the work directory and its status checked: the names
# (tar -t) TOP/ and TOP/<each of BINS and DOCS>, each once, and no other; the
# entries (tar -tv), as many and in that order: a directory for TOP/, a
# regular file for each of the eight (no directory under a program's name, no
# link, hard link, device or pipe). awk says ok, or the first that is not, and
# anything but ok refuses. Extracted in the work directory, owned by whoever
# runs this; the modes set, each (0755 the binaries, 0644 the license files:
# no setuid, no write but yours); then the new x0ne must run there (runs).
# Nothing is replaced before.
unpack() {
    a=${WORK}/${ASSET}
    { tar -tzf "$a" >"${WORK}/names" && tar -tvzf "$a" >"${WORK}/entries"; } ||
        die "cannot list ${ASSET} (tar). ${NOTHING}"
    mine "${WORK}/names"
    mine "${WORK}/entries"
    bad=$(awk -v top="$TOP" -v names="$BINS $DOCS" '
        BEGIN { want[top "/"] = 1; k = split(names, f, " "); for (i = 1; i <= k; i++) want[top "/" f[i]] = 1 }
        b { next }
        FILENAME == ARGV[1] {
            if (!($0 in want)) { print "the name " $0 ", which the release does not pack"; b = 1 }
            else if (seen[$0]++) { print "the name " $0 " twice"; b = 1 }
            name[FNR] = $0
            next
        }
        { n++; c = (name[FNR] == top "/") ? "d" : "-" }
        substr($0, 1, 1) != c { print "an entry that is not " (c == "d" ? "a directory" : "a regular file") ", as the release packs it: " $0; b = 1 }
        END {
            if (b) exit
            for (w in want) if (!(w in seen)) { print "no entry " w; exit }
            if (n != k + 1) { print "a detailed listing of " n + 0 " lines, not " k + 1; exit }
            print "ok"
        }' "${WORK}/names" "${WORK}/entries") || bad=
    [ "$bad" = ok ] || die "${ASSET} holds ${bad:-what awk could not read}. ${NOTHING}"
    tar -xzf "$a" -C "$WORK" --no-same-owner || die "cannot extract ${ASSET}. ${NOTHING}"
    t=${WORK}/${TOP}
    chmod 0700 "$t" || die "cannot set the mode of ${t}. ${NOTHING}"
    for f in $BINS; do chmod 0755 "${t}/${f}" || die "cannot set the mode of ${t}/${f}. ${NOTHING}"; done
    for f in $DOCS; do chmod 0644 "${t}/${f}" || die "cannot set the mode of ${t}/${f}. ${NOTHING}"; done
    runs "$t" || die "the downloaded x0ne ${why}. ${NOTHING}"
}

# runs <dir>: true when <dir>/x0ne --version exits 0 and prints the version
# line of x0ne-engine; else false, what it did in $why.
runs() {
    want="x0ne-engine ${TAG#v}"
    if ! out=$("$1/x0ne" --version 2>&1); then
        why="does not run on this machine: ${out:-no output}"
        return 1
    fi
    case "$NL$out$NL" in
        *"$NL$want$NL"* | *"$NL$want "*) return 0 ;;
    esac
    why="--version printed no line \"${want}\": ${out:-no output}"
    return 1
}

# ── Directories no other account can change ──────────────────────────────────
# Read with ls -ldn: the owner, and the mode. No member of a group is counted
# and no ACL is read: what an ACL grants is under the group bits of the mode
# (its mask), and a w there, or for others, is refused, or removed.

# dir_info <path>: di_mode and di_uid of <path> itself, as ls -ldn shows them
# (a link is not followed). False when ls fails, or prints no mode and number
# there; di keeps what it printed, its error too.
dir_info() {
    di_mode='' di_uid=''
    # shellcheck disable=SC2012 # one path; only the first three fields are read
    di=$(LC_ALL=C ls -ldn -- "$1" 2>&1) || return 1
    read -r di_mode _ di_uid _ <<EOF
$di
EOF
    case $di_uid in '' | *[!0123456789]*) return 1 ;; esac
}

# safe_dir <dir> above|home|own: true when <dir> is a directory (not a link)
# that you can search and that no other account can write. above, a
# directory above HOME: root's or yours, with no w for its group or for
# others in its mode, unless it is root's and sticky (STICKY then names it).
# home, HOME: yours, with no such w. own, one of the four directories the
# install uses, or a release's: yours; one that shows such a w is given
# chmod go-w, which is said, and read again. Else false, why in $why, the
# remedy in $fix.
safe_dir() {
    fix=$ELSEWHERE
    if ! dir_info "$1"; then
        why="$1 cannot be read (ls -ldn)"
        return 1
    fi
    case $di_mode in
        d*) ;;
        l*)
            why="$1 is a link: the install uses the directories themselves, never what a link leads to"
            return 1
            ;;
        *)
            why="$1 is not a directory (${di_mode})"
            return 1
            ;;
    esac
    if [ "$di_uid" != "$ME" ] && { [ "$2" != above ] || [ "$di_uid" != 0 ]; }; then
        why="$1 belongs to uid ${di_uid}: a directory above HOME must be root's or yours, HOME and those under it yours (uid ${ME})"
        return 1
    fi
    if [ ! -x "$1" ]; then
        why="$1 cannot be searched (no x permission for you)"
        quoted "$1" && fix="chmod u+x $Q"
        return 1
    fi
    case $di_mode in ?????-??-*) return 0 ;; esac
    if [ "$2" = above ] && [ "$di_uid" = 0 ]; then
        case $di_mode in
            ?????????[tT]*)
                STICKY=$1
                return 0
                ;;
        esac
    fi
    why="$1 is writable by its group or by others (${di_mode}): another account could change what is installed there"
    quoted "$1" && fix="chmod go-w $Q if it is not meant to be shared; otherwise ${ELSEWHERE}"
    [ "$2" = own ] || return 1
    was=$di_mode
    if chmod go-w -- "$1" && dir_info "$1"; then
        case $di_mode in
            ?????-??-*)
                say "Removed the write permission of group and others on $1 (chmod go-w; it was ${was})."
                return 0
                ;;
        esac
    fi
    why="$1 is writable by its group or by others (${di_mode:-unreadable}), and chmod go-w did not change that"
    fix=$ELSEWHERE
    return 1
}

# quoted <path>: Q, <path> as a shell reads it back: in single quotes, each '
# of it written '\''. For a command the user is given to run.
quoted() {
    Q='' q=$1
    while [ "$q" != "${q#*\'}" ]; do
        Q="${Q}${q%%\'*}'\\''"
        q=${q#*\'}
    done
    Q="'${Q}${q}'"
}

# there <path>: true when <path> is there, its mode and owner read (dir_info).
# False only when ls says that no such name is there (its words, in the C
# locale, end the message). Anything else ls says (a path too long, a read
# error) stops the run: a name that cannot be examined is never taken for one
# that is not there.
there() {
    dir_info "$1" && return 0
    case $di in *": No such file or directory") return 1 ;; esac
    die "$1 cannot be examined (${di:-ls -ldn printed nothing}): whether it is there is not known. ${NOTHING}"
}

# check <dir> above|home|own: safe_dir, or the refusal.
check() {
    safe_dir "$@" || die "${why}. Fix: ${fix}. ${NOTHING}"
}

# private <path>: true when <path> is yours and its mode shows nothing for
# its group and for others, as ls -ldn shows it (a set-group-ID bit, which a
# directory passes on to those made in it, gives no permission): a mount
# that keeps no mode may show other than what was asked.
private() {
    if dir_info "$1" && [ "$di_uid" = "$ME" ]; then
        case $di_mode in ????------* | ????--S---*) return 0 ;; esac
    fi
    return 1
}

# mine <file>: a file the install wrote in its work directory, given 0600
# (under a default ACL the umask does not apply), then private, or refused.
mine() {
    chmod 0600 -- "$1" || die "cannot set the mode of ${1}. ${NOTHING}"
    private "$1" ||
        die "$1 is not private to you (${di_mode:-unreadable}, uid ${di_uid:-unknown}): another account could read or change it. ${NOTHING}"
}

# home_dirs install|uninstall: H, the path the system resolves HOME to (cd -P
# then pwd -P, in a subshell: every link is followed by the system, none is
# read here), used from then on in place of HOME; each directory from / down
# to H held as one above HOME, then H as HOME. Then ~/.local, ~/.local/lib,
# LIB (~/.local/lib/x0ne) and BIN (~/.local/bin), in that order, each held as
# the install's own before anything is looked for or made in it; for an
# install, made 0755 (mkdir -m: whatever the umask or a default ACL) when
# missing; for an uninstall, nothing below a missing one is used, and with no
# ~/.local there is nothing to remove (missing: what ls itself says is not
# there, never what it could not examine). The lock is taken in ~/.local once
# that directory passed, before anything under it is held or made: what
# precedes it is the making of ~/.local, or its chmod go-w, which stay. LIB_OK
# and BIN_OK say that LIB and BIN were there and passed. Then what LIB holds
# is listed, once, by ls, whose failure stops the run before anything is
# removed or asked for (HELD, a name a line, as it is: GNU ls would quote
# it on the word of a QUOTING_STYLE exported); BIN may be neither LIB nor a
# directory that LIB holds (by a mount; a link there is not followed), each
# compared by its own name, whatever it holds (apart); and RELS is given the
# names of releases among those lines (tag_ok), for uninstall. An install
# looks at BIN and at the names of its commands (apart, names) before any of
# it too: what it refuses there leaves HOME as it was.
home_dirs() {
    case ${HOME:-} in
        /*) ;;
        *) die "HOME (${HOME:-}) is not an absolute path: the install goes under it. ${NOTHING}" ;;
    esac
    # A sentinel keeps a line feed that ends the path, which $(...) would drop.
    H=$(cd -P -- "$HOME" 2>/dev/null && pwd -P && echo .) ||
        die "HOME (${HOME}) is not a directory you can enter: the install goes under it. ${NOTHING}"
    H=${H%.}
    H=${H%"$NL"}
    d='' rest=${H#/}
    check / above
    while [ -n "$rest" ]; do
        d=$d/${rest%%/*}
        case $rest in
            */*) rest=${rest#*/} ;;
            *) rest= ;;
        esac
        check "$d" above
    done
    check "$H" home
    H=${H%/}
    LIB=$H/.local/lib/x0ne
    BIN=$H/.local/bin
    LIB_OK='' BIN_OK='' HELD='' RELS=''
    if [ "$1" = install ] && plain "$H/.local" && plain "$BIN"; then
        ! plain "$LIB" || apart
        names
    fi
    here "$H/.local" "$1" || return 0
    lock "$H/.local/.x0ne-install.lock"
    if here "$H/.local/lib" "$1" && here "$LIB" "$1"; then LIB_OK=1; fi
    if here "$BIN" "$1"; then BIN_OK=1; fi
    [ -z "$LIB_OK" ] || HELD=$(QUOTING_STYLE=literal LC_ALL=C ls -A -- "$LIB" 2>&1) ||
        die "${LIB} cannot be listed (${HELD:-ls failed}): what it holds is not known. ${NOTHING}"
    [ -z "$LIB_OK" ] || apart
    # Split at line feeds alone, in the shell: nothing is read, so no read fails.
    IFS=$NL
    for n in $HELD; do ! tag_ok "$n" || RELS="${RELS} ${n}"; done
    unset IFS
}

# here <dir> install|uninstall: <dir> held as the install's own; when it is
# not there (there), made 0755 (install), or false (uninstall: nothing below
# it is used).
here() {
    if ! there "$1"; then
        [ "$2" = install ] || return 1
        mkdir -m 0755 -- "$1" || die "cannot make ${1}. ${NOTHING}"
    fi
    check "$1" own
}

# apart: BIN is neither LIB nor a directory that LIB holds, or the refusal.
# find gives each name whole, whatever it holds (a line feed too), to the sh
# that compares it; its status says that it saw them all. BIN reaches that sh
# through the environment: as an argument, find would put the name in it
# wherever it holds {}. From /, in a subshell: GNU find fails where it cannot
# come back to the directory it started in.
apart() {
    # shellcheck disable=SC2016 # read by the sh that find runs
    same=$(cd / && BIN_AT=$BIN find "$LIB" -maxdepth 1 ! -type l -exec sh -c '[ "$1" -ef "$BIN_AT" ]' sh {} \; -print 2>&1) ||
        die "${LIB} cannot be searched (${same:-find failed}): what it holds is not known. ${NOTHING}"
    [ -z "$same" ] || die "${BIN} is ${same}, one directory (by a mount): the commands would be written among what it holds. ${NOTHING}"
}

# plain <dir>: true when <dir> is a directory (not a link) that you can
# search: what it holds can be read before it is held as the install's own.
plain() {
    dir_info "$1" || return 1
    case $di_mode in d*) [ -x "$1" ] ;; *) return 1 ;; esac
}

# link_of <name>: to, the text of the link BIN/<name>, read whole (a final
# line feed kept). True when it is one this script makes for that command,
# ../lib/x0ne/<d>/<name>, d the name of a release (tag_ok) or bin
# (0.2.0-beta.8); else false, d empty.
link_of() {
    to=$(readlink -- "${BIN}/$1" && echo .) || die "the link ${BIN}/$1 cannot be read (readlink). ${NOTHING}"
    to=${to%"${NL}."}
    d=${to#../lib/x0ne/}
    d=${d%/"$1"}
    { [ "$to" = "../lib/x0ne/${d}/$1" ] && { tag_ok "$d" || [ "$d" = bin ]; }; } || d=''
    [ -n "$d" ]
}

# names: for an install, what is at the name of each command in BIN. Nothing,
# or a link this script makes (link_of), whether the release it leads to is
# still there or not: that name is the install's. Anything else is another's,
# and the refusal, with nothing written: a directory always; an x0ne unless
# --replace-x0ne was given (OTHER then says that it is replaced); another
# command, for you to remove. A file under one of these two may be the copy
# that 0.2.0-beta.7 put there: nothing here tells it from another's.
names() {
    OTHER=
    for n in $LINKS; do
        f=${BIN}/${n} was=
        there "$f" || continue
        case $di_mode in
            d*) die "${f} is a directory, where the command ${n} goes: remove it, then run this script again. ${NOTHING}" ;;
            l*) ! link_of "$n" || continue ;;
            -*) was=" (or v0.2.0-beta.7 did, which put a copy there, not a link)" ;;
        esac
        [ "$n" = x0ne ] || die "${f} is there and x0ne Engine did not install it${was}. ${NOTHING} Remove it, then run this script again."
        [ -n "$REPLACE" ] || die "${f} is there and x0ne Engine did not install it. ${OTHER_X0NE} ${NOTHING} To replace it, run this script again with --replace-x0ne."
        OTHER=", in place of what x0ne Engine did not install"
    done
}

# ── Install, uninstall ───────────────────────────────────────────────────────

WORK=
LINK_NEW=
STICKY=
LOCK=
FAILED=
REPLACE=
OTHER=
# rm_release <dir>: for the clean-up, what this run extracted or wrote in
# <dir>, the eight files and the receipt, each removed by its name (rm, never
# -r), then <dir> if nothing else is in it (rmdir). A name that rm could not
# remove is added to FAILED. False when <dir> stays, rmdir's own words in $why.
rm_release() {
    for f in $RECEIPT $BINS $DOCS; do rm -f -- "$1/$f" || FAILED="${FAILED}${NL}  $1/$f"; done
    why=$(rmdir -- "$1" 2>&1)
}

# receipt <tag>: R, the lines of the receipt an install left in LIB/<tag>: the
# SHA-256 and the name of each of the eight files it put there, as a line of
# SHA256SUMS has them, then the text of the three links it makes. Read only
# from a directory that is there (a link is not followed) and held as the
# install's own, like the four above (yours; chmod go-w when its group or
# others can write it), and only when the receipt is a regular file of yours
# that no other account can write. Else false, R empty, and why in $why
# (empty: no such name there; a link or a file under that name is said not
# to be a directory). What cannot be examined or read stops the run.
# For bin, the directory of an install made by 0.2.0-beta.8, held the same
# way, R is BETA8: that install left no receipt, and this script knows its
# four binaries and its three links.
receipt() {
    R='' why=''
    { [ -n "$LIB_OK" ] && there "${LIB}/$1"; } || return 1
    why="it is not a directory (a link is not followed)"
    case $di_mode in d*) check "${LIB}/$1" own ;; *) return 1 ;; esac
    [ "$1" != bin ] || R=$BETA8
    [ "$1" != bin ] || return 0
    why="it has no receipt of this script (${RECEIPT}, a regular file of yours that you alone can write)"
    there "${LIB}/$1/${RECEIPT}" || return 1
    case "${di_mode} ${di_uid}" in -????-??-*" ${ME}") ;; *) return 1 ;; esac
    R=$(cat -- "${LIB}/$1/${RECEIPT}") || die "${LIB}/$1/${RECEIPT} cannot be read (cat). ${NOTHING}"
}

# listed <line>: true when the receipt R holds that line, whole.
listed() {
    case "${NL}${R}${NL}" in *"${NL}$1${NL}"*) ;; *) return 1 ;; esac
}

# gone <dir> [<receipt>]: <dir> removed if it is empty (rmdir), its receipt
# first when it has one and holds nothing else. One that holds anything else
# is kept, its receipt with it, which is said, and is no failure: once what
# is yours there is removed, --uninstall removes the rest. One that cannot
# be listed is tried all the same (its receipt, which is this script's, then
# rmdir, which removes an empty directory and no other). One that rm or
# rmdir leaves is added to FAILED, with their words. (A . after what ls
# prints: $(...) drops a name of line feeds alone, never that; the receipt's
# name as it is, whatever QUOTING_STYLE.)
gone() {
    why="rm left $1/${2:-}"
    if held=$(QUOTING_STYLE=literal ls -A -- "$1" 2>/dev/null && echo .) && [ "$held" != "${2:+$2$NL}." ]; then
        say "Kept $1: it is not empty${2:+ (its receipt stays with what else it holds)}."
    elif { [ -z "${2:-}" ] || rm -f -- "$1/$2"; } && why=$(rmdir -- "$1" 2>&1); then
        say "Removed $1"
    else
        FAILED="${FAILED}${NL}  $1 (${why})"
    fi
}

# lock <dir>: one install or uninstall at a time: <dir>, which mkdir makes or
# fails at (no -p). LOCK names it, for the clean-up, only once this run made
# it: the lock of another run is never removed. Between the mkdir and that
# name no signal is taken (ignored): none finds a lock that is made and not
# yet named. The same holds wherever this run makes what its clean-up must
# know: the work directory, each link not yet renamed. From the lock on, HUP
# (a terminal that closes), INT, QUIT, PIPE (a reader of its output that
# leaves) and TERM end the run through its clean-up; before the lock there
# is nothing to clean up.
lock() {
    trap '' HUP INT QUIT PIPE TERM
    if ! why=$(mkdir -m 0700 -- "$1" 2>&1); then
        [ -L "$1" ] || [ -e "$1" ] || die "cannot make $1 (${why}). ${NOTHING}"
        die "$1 is there: another install or uninstall is at work, or one that was killed left it. ${NOTHING} If none is running: rmdir \"\$HOME/.local/${1##*/}\", then run this script again."
    fi
    LOCK=$1
    trap 'exit 130' HUP INT QUIT PIPE TERM
}

# cleanup <status>: what this run made, by name, no signal taken from its
# first command on: the link it made and did not rename yet; in the work
# directory, which WORK names only once it was seen private, the files this
# script wrote and those it extracted; then that directory (rmdir); then its
# lock. Whatever rm or rmdir leaves is noted and does not stop it: each is
# named at the end, the lock too, and a run that had not failed fails (the
# status of an error before it is kept). Nothing is moved, and nothing
# removed that this run did not make.
cleanup() {
    trap '' HUP INT QUIT PIPE TERM
    FAILED=
    [ -z "$LINK_NEW" ] || rm -f -- "$LINK_NEW" || FAILED="${NL}  ${LINK_NEW}"
    if [ -n "$WORK" ]; then
        for f in SHA256SUMS SHA256SUMS.sig allowed_signers "$ASSET" names entries; do rm -f -- "${WORK}/${f}" || FAILED="${FAILED}${NL}  ${WORK}/${f}"; done
        [ ! -d "${WORK}/${TOP}" ] || rm_release "${WORK}/${TOP}" || FAILED="${FAILED}${NL}  ${WORK}/${TOP} (${why})"
        why=$(rmdir -- "$WORK" 2>&1) || FAILED="${FAILED}${NL}  ${WORK} (${why})"
    fi
    [ -z "$LOCK" ] || why=$(rmdir -- "$LOCK" 2>&1) || FAILED="${FAILED}${NL}  ${LOCK} (${why}): the lock, and no install or uninstall runs while it is there"
    [ -z "$FAILED" ] || printf 'error: %s\n' "the clean-up could not remove:${FAILED}" >&2 || :
    [ -z "$FAILED" ] || [ "$1" != 0 ] || exit 1
}

# old_layout: what an install made before 0.2.0-beta.9 left in LIB/bin, a
# directory (not a link: what it leads to is not this script's), which an
# install leaves there, and says so: --uninstall removes what BETA8 lists.
old_layout() {
    if [ ! -L "${LIB}/bin" ] && [ -d "${LIB}/bin" ]; then
        say "${LIB}/bin holds an install made before 0.2.0-beta.9, kept: --uninstall removes it (docs/install.md)."
    fi
}

# put_in_place: LIB/TAG held as the install's own (made 0755 when missing).
# Then the receipt, written in the work directory (R: the SHA-256 and the
# name of each verified file, the text of each link; 0600), and after it
# each of the eight verified files, given a second name there, a hard
# link (ln: link(2) fails across a mount point, whatever is mounted, and
# copies nothing), renamed onto its own name in that same directory, which
# replaces the file or link of that name and nothing else: no file is ever
# copied there, a release installed before is never away, and what else its
# directory holds stays. Then the x0ne now there must run, from there
# (runs), before any link moves. Then each command's link made beside its
# name, ../lib/x0ne/TAG/<name>, seen to lead to that program, a regular file
# that can run (under a mount that follows no link it does not: refused),
# and renamed onto its name, which names just found to be the install's to
# replace. LINK_NEW names the link not renamed yet, of a file or of a
# command, once ln made it, and only then, no signal taken between the two.
# What ln or mv says of a failure is given, and what to do: no file
# that works is said to be in the way.
put_in_place() {
    v=${LIB}/${TAG} R=''
    here "$v" install
    for f in $BINS $DOCS; do s=$(sha256sum <"${WORK}/${TOP}/${f}") || die "the SHA-256 of ${f} could not be computed (sha256sum). ${NOTHING}"; R="${R}${s%% *}  ${f}${NL}"; done
    for n in $LINKS; do R="${R}../lib/x0ne/${TAG}/${n}${NL}"; done
    printf '%s' "$R" >"${WORK}/${TOP}/${RECEIPT}" || die "cannot write ${WORK}/${TOP}/${RECEIPT}. ${NOTHING}"
    mine "${WORK}/${TOP}/${RECEIPT}"
    for f in $RECEIPT $BINS $DOCS; do
        trap '' HUP INT QUIT PIPE TERM
        why=$(ln -T -- "${WORK}/${TOP}/${f}" "${v}/.x0ne-new.$$" 2>&1) ||
            die "cannot link ${f} into ${v} (${why:-ln failed}): the install stopped at that file; those before it are renamed there already, and no link of a command was changed. A file gets its name there by a hard link and a rename, never by a copy: that link is refused across a mount point or a subvolume, and by a filesystem without hard links (then ${ELSEWHERE}). Else resolve ln's error (a name .x0ne-new.$$ left there: remove it), then run this script again."
        LINK_NEW=${v}/.x0ne-new.$$
        trap 'exit 130' HUP INT QUIT PIPE TERM
        mv -fT -- "$LINK_NEW" "${v}/${f}" ||
            die "cannot rename ${f} into ${v} (mv's error is above): the install stopped at that file. Those before it are renamed there already, and no link was changed: a command that led to ${TAG} runs what that directory holds now. Resolve that error (a directory at that name: remove it), then run this script again."
        LINK_NEW=
    done
    runs "$v" ||
        die "the x0ne now in ${v} ${why}. The eight files are renamed there, and no link was changed: a command that led to ${TAG} runs them. Is that directory where programs cannot run (a mount with noexec)?"
    say "Installed ${v}"
    for n in $LINKS; do
        trap '' HUP INT QUIT PIPE TERM
        why=$(ln -sT -- "../lib/x0ne/${TAG}/${n}" "${BIN}/.x0ne-link.$$" 2>&1) ||
            die "installed in ${v}, but the link of ${n} could not be made as ${BIN}/.x0ne-link.$$ (${why:-ln failed}). Resolve that error (that name left there: remove it), then run this script again."
        LINK_NEW=${BIN}/.x0ne-link.$$
        trap 'exit 130' HUP INT QUIT PIPE TERM
        # shellcheck disable=SC3013 # -ef: as in home_dirs
        { [ -f "$LINK_NEW" ] && [ -x "$LINK_NEW" ] && [ "$LINK_NEW" -ef "${v}/${n}" ]; } ||
            die "installed in ${v}, but the link made for ${n} in ${BIN} does not lead to ${v}/${n}, a program that can run: is ${BIN} where no link is followed (a mount with nosymfollow)? The command ${n} was left as it was."
        mv -fT -- "$LINK_NEW" "${BIN}/${n}" ||
            die "installed in ${v}, but ${BIN}/${n} could not be made its link (mv's error is above): resolve it, then run this script again."
        LINK_NEW=
        [ "$n" = x0ne ] || OTHER=
        say "Linked ${BIN}/${n} -> ../lib/x0ne/${TAG}/${n}${OTHER}"
    done
    old_layout
    say ""
    say "The commands are in ${BIN}. This script edits no shell file."
    # A line for a startup file outlives the install: only for a path no other
    # account can take over, which a PATH entry and a shell line read as it is.
    if [ -n "$STICKY" ]; then
        say "No line for a shell startup file is suggested: ${STICKY}, above HOME, is root's,"
        say "sticky and writable by others, where HOME could be removed and its name taken."
        return
    fi
    case $BIN in
        *[!0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz/._+@,\ -]*)
            say "No line for a shell startup file is suggested: ${BIN} holds a character that a"
            say "PATH entry or a shell line reads otherwise (a colon, a quote, a \$ or a \\, say)."
            ;;
        *)
            say "If your shell does not find x0ne, add this line to your shell startup file"
            say "(~/.profile, ~/.bashrc or ~/.zshrc):"
            say "  export PATH=\"${BIN}:\$PATH\""
            ;;
    esac
}

# uninstall: by the receipts, of what home_dirs found there and checked,
# nothing else, in two steps: a plan, then what it holds. The plan, while
# nothing is removed yet. First, for LIB/bin (an install made by
# 0.2.0-beta.8) and each directory of LIB with the name of a release (RELS:
# the list home_dirs took, by a command whose status is checked) that has a
# receipt (bin's is BETA8): each of the eight names there that is a regular
# file whose SHA-256 the receipt lists under that name (f:<dir>/<name>); one
# that is anything else is kept, named, and noted (stay); and the directory
# itself when none was kept (d:<dir>). A directory without a receipt, or a
# link or a file under such a name, is kept, and named, with all it holds.
# Then each command x0ne, x0ne-engine and x0ne-engine-proxy in BIN that is a
# link whose text, read whole (a final line feed kept), is
# ../lib/x0ne/<dir>/<name>, <dir> the name of a release (tag_ok) or bin, and
# a line of the receipt of LIB/<dir>, unless the program it leads to was
# just kept: a command goes with its program, never without it
# (c:<dir>/<name>). A command that is there and is anything else (no link, a
# link with another text, one no receipt lists, one whose program stays) is
# kept, and named with the reason. What cannot be examined or read stops the
# run there, nothing removed. Then the plan, in this order, so that a
# command is removed only after the program it leads to. Each file (one that
# rm leaves is added to FAILED, and noted in stay); then each command: one
# whose program rm just left is kept, and named, as one whose program was
# kept is; one that rm leaves is added to FAILED, and its directory noted;
# then each directory none of whose files, and no command into which, rm
# left (gone, with its receipt but for bin, which has none in it): a
# receipt stays as long as something it lists does, and the next run goes
# by it; then LIB (gone). rm removes a link, never what it leads to, and no
# directory; rmdir, an empty directory. What is in FAILED is named at the
# end, and the uninstall fails.
uninstall() {
    files='' cmds='' dirs='' stay=''
    for n in bin $RELS; do
        d=${LIB}/${n}
        if ! receipt "$n"; then
            [ -z "$why" ] || say "Kept ${d}: ${why}; nothing in it is removed (docs/install.md says how, by hand)."
            continue
        fi
        whole=1
        for f in $BINS $DOCS; do
            there "${d}/${f}" || continue
            case $di_mode in -*) s=$(sha256sum <"${d}/${f}") || die "${d}/${f} cannot be read (sha256sum). ${NOTHING}" ;; *) s=none ;; esac
            if listed "${s%% *}  ${f}"; then files="${files} f:${n}/${f}"; else whole='' stay="${stay} ${n}/${f}" && say "Kept ${d}/${f}: it is not the file its receipt lists (another SHA-256, or no regular file)."; fi
        done
        [ -z "$whole" ] || dirs="${dirs} d:${n}"
    done
    for n in $LINKS; do
        f=${BIN}/${n}
        { [ -n "$BIN_OK" ] && there "$f"; } || continue
        case $di_mode in l*) ;; *) say "Kept ${f}: it is no link, and the commands of this script are links." && continue ;; esac
        if ! link_of "$n"; then say "Kept ${f}: its link is not one this script makes (../lib/x0ne/<version>/${n})."; continue; fi
        if ! { receipt "$d" && listed "$to"; }; then say "Kept ${f}: no receipt of this script in ${LIB}/${d} lists it."; continue; fi
        case " ${stay} " in *" ${d}/${n} "*) say "Kept ${f}: ${LIB}/${d}/${n}, which it leads to, is kept." ;; *) cmds="${cmds} c:${d}/${n}" ;; esac
    done
    for p in $files $cmds $dirs; do
        t=${p#?:} r=$RECEIPT
        [ "$p" != d:bin ] || r=''
        case $p in
            f:*) rm -f -- "${LIB}/${t}" || FAILED="${FAILED}${NL}  ${LIB}/${t}" stay="${stay} ${t}" ;;
            c:*)
                case " ${stay} " in
                    *" ${t} "*) say "Kept ${BIN}/${t#*/}: ${LIB}/${t}, which it leads to, could not be removed." ;;
                    *) if rm -f -- "${BIN}/${t#*/}"; then say "Removed ${BIN}/${t#*/}"; else FAILED="${FAILED}${NL}  ${BIN}/${t#*/}" stay="${stay} ${t%/*}/"; fi ;;
                esac
                ;;
            *) case " ${stay}" in *" ${t}/"*) ;; *) gone "${LIB}/${t}" "$r" ;; esac ;;
        esac
    done
    [ -z "$LIB_OK" ] || gone "$LIB"
    say "Kept the model cache (\$X0NE_ENGINE_HOME, default ~/.cache/x0ne-engine) and the${NL}session logs (~/.local/state/x0ne-engine); remove them by hand if you wish."
    [ -z "$FAILED" ] || die "these could not be removed:${FAILED}"
}

main() {
    action=install asked=''
    while [ $# -gt 0 ]; do
        case "$1" in
            -h | --help)
                usage
                exit 0
                ;;
            --uninstall) action=uninstall ;;
            --replace-x0ne) REPLACE=1 ;;
            --version)
                [ $# -ge 2 ] || die "--version needs a value (e.g. ${VERSION})"
                X0NE_ENGINE_VERSION=$2 asked=1
                shift
                ;;
            --version=*) X0NE_ENGINE_VERSION=${1#--version=} asked=1 ;;
            *)
                usage >&2
                exit 2
                ;;
        esac
        shift
    done
    [ "$action" != uninstall ] || [ -z "${asked}${REPLACE}" ] ||
        die "--uninstall removes every version this script installed, and takes neither --version nor --replace-x0ne. Nothing was removed."
    need id ls chmod mkdir rm rmdir find readlink
    ME=$(id -u)
    # The clean-up, on every way out, with the status the script ends with;
    # lock traps the signals that lead to it.
    trap 'cleanup "$?"' EXIT
    if [ "$action" = uninstall ]; then
        NOTHING="Nothing was removed."
        need cat sha256sum
        home_dirs uninstall
        uninstall
        exit 0
    fi
    resolve_tag
    case $RELEASES_URL in
        https://*) ;;
        *) die "X0NE_ENGINE_RELEASES_URL is ${RELEASES_URL}: a mirror is reached over https only. ${NOTHING}" ;;
    esac
    platform
    need curl timeout tar gzip head wc awk mv ln sha256sum ssh-keygen
    # -Y verify came with OpenSSH 8.1; its usage text names it (8.0's does not).
    # Asked for its usage, it exits 1: the text alone is read.
    sk=$(ssh-keygen -Y 2>&1) || true
    case $sk in
        *"-Y verify"*) ;;
        *) die "this ssh-keygen cannot verify signatures (no 'ssh-keygen -Y verify'): install OpenSSH 8.1 or later, then run this script again. ${NOTHING}" ;;
    esac
    # Before any request: the directories, checked and made, the lock taken,
    # and the names of the commands, read again under it.
    home_dirs install
    names
    # What the install writes in its work directory is the user's alone (0600,
    # 0700). WORK names that directory, for the downloads and for the clean-up,
    # only once mkdir made it and it is seen private: one that is not is
    # removed here if it is empty (rmdir), and nothing in it is touched. No
    # signal is taken from the mkdir until WORK names it.
    umask 077
    trap '' HUP INT QUIT PIPE TERM
    mkdir -m 0700 -- "${LIB}/.install.$$" ||
        die "cannot make the work directory ${LIB}/.install.$$: an install that was stopped may have left it (remove it). ${NOTHING}"
    if ! private "${LIB}/.install.$$"; then
        rmdir -- "${LIB}/.install.$$" || :
        die "${LIB}/.install.$$ is not private to you (${di_mode:-unreadable}, uid ${di_uid:-unknown}): another account could read or change it. ${NOTHING}"
    fi
    WORK=${LIB}/.install.$$
    trap 'exit 130' HUP INT QUIT PIPE TERM
    download_sums
    verify_signature
    download_archive
    verify_checksum
    unpack
    # Another installer does not take this lock: read once more, after the
    # downloads, while no version is put in place yet.
    names
    put_in_place
}

main "$@"
