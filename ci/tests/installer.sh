#!/bin/sh
# Tests of install.sh against fake releases served on 127.0.0.1: HTTPS with a certificate
# made here, plain HTTP, and an HTTPS redirect to HTTP. Each case runs the installer with
# its own HOME and install directory, and a PATH without the real gh. The releases are
# signed with a TEST key made here, which replaces the release key in a copy of install.sh.
# Cases: install (the default version, --version, X0NE_ENGINE_VERSION), the three requests
# and nothing else; the layout: the binaries in a directory of their own, which group and
# others cannot write (0755 if it existed 0775), the commands x0ne, x0ne-engine and x0ne-engine-proxy linked into the
# install directory, whose mode stays as it was (0775 included), an earlier install's files
# there replaced or removed, a second install that changes nothing, the two directories equal
# refused, the binaries' directory where a command goes refused; a release without x0ne (the
# layout of 0.2.0-beta.7 and before): the other three installed, an earlier install's x0ne
# and its link removed, an x0ne of someone else's kept; the binaries' directory: one of another
# account refused (as root), its mode never widened (0700 kept), a planted .x0ne-engine.new link
# removed, never followed, a binary's name planted as a link to a directory removed, never
# followed, as a directory refused, and so .x0ne.new; the commands' links, in a 0775 install
# directory, never put into a directory or through a link planted at their names; the last check run from the binaries' directory, never through a link
# (the command x0ne replaced once linked), and wanting the line "x0ne-engine <version>" (a release
# whose x0ne-engine answers as x0ne does of a program it refuses); with the real binaries, each one
# an ELF program, x0ne --version and x0ne list through the link of a 0775 directory, and a program
# of another account planted in a 0775 binaries' directory refused by x0ne (as root); the signature (missing, not a signature, another key, another namespace,
# SHA256SUMS replaced, the signed list of another release, no release line, no ssh-keygen,
# an ssh-keygen without -Y verify, the key overridden from the environment), refused before
# the archive is downloaded; checksum mismatch, SHA256SUMS missing, archive not listed,
# unsupported OS and CPU (a fake uname), a binary that does not run (the old install is
# kept), http and redirects to http, no curl, provenance (a fake gh: absent, too old, logged
# out, verifies, fails), uninstall. Then the .deb steps of docs/install.md and "Verify a release by
# hand", replayed with sh and bash: each stops at the first check that fails, a head or an
# awk that fails after a good line included, and downloads the asset only once the signature
# and the list verify.
# The release key of install.sh and of docs/install.md is checked against its fingerprint,
# written below. docs/BRANCHING.md step 7, the maintainer's signature of SHA256SUMS, is
# replayed with the TEST key and a fake gh: the attestation refused, the list of another
# release, the draft's files replaced after the upload, a gh older than 2.102.0.
# Without the glibc loader (Alpine), of install.sh only the refusal is tested.
# Adapted from x0ne-Harness scripts/test-install-https-only.sh and test-install-provenance.sh.
#
#   sh ci/tests/installer.sh            (ci/install-matrix.sh runs it in four distributions)
#
# ENGINE_ARCHIVE=<x0ne-engine-x86_64-unknown-linux-gnu.tar.gz> serves that archive (real
# binaries) as the good release. INSTALL_SH overrides the script under test. Needs curl,
# openssl, python3, tar, gzip, ssh-keygen, cmp. Writes only under a temporary directory.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
installer=${INSTALL_SH:-$root/install.sh}
readme=$root/docs/install.md
tmp=$(mktemp -d)
# shellcheck disable=SC2317,SC2329 # reached through the EXIT trap
cleanup() {
    if [ -f "$tmp/pids" ]; then
        while read -r p; do kill "$p" 2>/dev/null || true; done <"$tmp/pids"
    fi
    rm -rf "$tmp"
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

# The release workflow makes the assets these cases fake, under these names.
wf="$root/.github/workflows/release.yml"
if [ -f "$wf" ]; then
    # shellcheck disable=SC2016 # literal workflow text
    for want in "TARGET: $target" 'name="x0ne-engine-${TARGET}"' 'tar --sort=name' \
        'cp out/x0ne out/x0ne-engine out/x0ne-engine-cloud out/x0ne-engine-proxy' \
        'dist/x0ne-engine_amd64.deb' 'cp install.sh dist/install.sh' 'SHA256SUMS' \
        'actions/attest-build-provenance@'; do
        grep -qF -e "$want" "$wf" || ko "release.yml: no \"$want\""
    done
    [ "$fail" = 1 ] || ok "release.yml makes $asset, x0ne-engine_amd64.deb, install.sh, SHA256SUMS, attested"
    # Its "SHA256SUMS" step, replayed in a fake workspace with bash as on the runner: the
    # first line is the one install.sh wants for the tag, and sha256sum -c takes the list.
    if command -v bash >/dev/null 2>&1; then
        awk 'index($0, "- name: SHA256SUMS") { f = 1; next }
            f && /^ *run: \|/ { r = 1; next }
            r && /^ *- (name|uses):/ { exit }
            r { print }' "$wf" | sed 's/^          //' >"$tmp/sums-step.sh"
        mkdir -p "$tmp/ws/dist"
        for f in a.tar.gz b.deb c.cdx.json binaries.sha256; do printf '%s\n' "$f" >"$tmp/ws/dist/$f"; done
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

# The installer under test: install.sh with the TEST key in place of the release key, nothing else.
sed "s|$real_key|$test_key|g" "$installer" >"$tmp/install.sh"
if [ "$(grep -c -F -e "$real_key" "$installer")" = 1 ] && ! grep -q -F -e "$real_key" "$tmp/install.sh" &&
    [ "$(grep -v '^ALLOWED_SIGNER=' "$installer" | cksum)" = "$(grep -v '^ALLOWED_SIGNER=' "$tmp/install.sh" | cksum)" ]; then
    ok "install.sh under test: its one release key line, with a TEST key"
else
    echo "FAIL  install.sh: the release key is not on exactly one ALLOWED_SIGNER line"
    exit 1
fi
under_test=$installer
installer=$tmp/install.sh

# ── Fake releases ────────────────────────────────────────────────────────────
# archive <file> <marker> [<x0ne-engine body>] [flat|noproxy|nox0ne]: scripts that print
# "<name> <marker>", in x0ne-engine-<target>/ as the release workflow packs them. A release
# that installs has a marker that starts with its version: the installer ends by wanting the
# line "x0ne-engine <version>". Its x0ne,
# as the real one, answers --help alone, and runs the x0ne-engine next to its real file with
# its arguments (after its own line for --version).
archive() {
    d="$tmp/pack/x0ne-engine-$target"
    rm -rf "$tmp/pack"
    mkdir -p "$d"
    for b in $bins; do
        printf '#!/bin/sh\necho "%s %s"\n' "$b" "$2" >"$d/$b"
        chmod 0755 "$d/$b"
    done
    # shellcheck disable=SC2016 # the fake's own text
    printf '#!/bin/sh\ncase "${1:-}" in\n--help) echo "x0ne %s: help"; exit 0 ;;\n--version) echo "x0ne %s" ;;\nesac\nexec "$(dirname "$(readlink -f "$0")")/x0ne-engine" "$@"\n' "$2" "$2" >"$d/x0ne"
    [ -z "${3:-}" ] || printf '#!/bin/sh\n%s\n' "$3" >"$d/x0ne-engine"
    case "${4:-}" in
        flat) tar -czf "$1" -C "$d" . ;;
        noproxy) rm "$d/x0ne-engine-proxy" && tar -czf "$1" -C "$tmp/pack" "x0ne-engine-$target" ;;
        nox0ne) rm "$d/x0ne" && tar -czf "$1" -C "$tmp/pack" "x0ne-engine-$target" ;;
        *) tar -czf "$1" -C "$tmp/pack" "x0ne-engine-$target" ;;
    esac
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
# "# x0ne-Engine <tag>" the release workflow writes first (<tag>: the directory's name).
sums() {
    dir=$1
    shift
    {
        printf '# x0ne-Engine %s\n' "${dir##*/}"
        (cd "$dir" && for f in "$@"; do printf '%s  %s\n' "$(sha "$f")" "$f"; done)
    } >"$dir/SHA256SUMS"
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
printf 'other\n' >"$r/x0ne-engine-other.txt"
deb "$r" GOOD
sums "$r" "$asset" x0ne-engine-other.txt x0ne-engine_amd64.deb
sign "$r"
goodrel=$r
older=$(release good v0.0.1-test)
archive "$older/$asset" "0.0.1-test OLDER"
deb "$older" OLDER
sums "$older" "$asset" x0ne-engine_amd64.deb
sign "$older"
# bad: the good SHA256SUMS and signature, the archive with one byte changed.
r=$(release bad)
cp "$goodrel/$asset" "$goodrel/SHA256SUMS" "$goodrel/SHA256SUMS.sig" "$r/"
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
r=$(release flat)
archive "$r/$asset" FLAT "" flat
sums "$r" "$asset"
sign "$r"
r=$(release noproxy)
archive "$r/$asset" NOPROXY "" noproxy
sums "$r" "$asset"
sign "$r"
# nox0ne: the layout of 0.2.0-beta.7 and the releases before it, which have no x0ne.
r=$(release nox0ne)
archive "$r/$asset" "$version NOX0NE" "" nox0ne
sums "$r" "$asset"
sign "$r"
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
sums "$r" "$asset" x0ne-engine_amd64.deb
cp "$goodrel/SHA256SUMS.sig" "$r/"
# otherkey: signed by another key.
r=$(release otherkey)
archive "$r/$asset" OTHERKEY "$evil"
deb "$r" OTHERKEY
sums "$r" "$asset" x0ne-engine_amd64.deb
sign "$r" other
# othernamespace: the release key, the namespace of a signed git commit.
r=$(release othernamespace)
archive "$r/$asset" OTHERNAMESPACE "$evil"
sums "$r" "$asset"
sign "$r" release git
# replay: the signed release v0.0.1-test, served as v$version.
r=$(release replay)
cp "$older/$asset" "$older/x0ne-engine_amd64.deb" "$older/SHA256SUMS" "$older/SHA256SUMS.sig" "$r/"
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

# ── Servers: HTTPS (files, and /redirect/ to HTTP), plain HTTP ───────────────
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=127.0.0.1 \
    -addext subjectAltName=IP:127.0.0.1 \
    -keyout "$tmp/key.pem" -out "$tmp/cert.pem" >/dev/null 2>&1
python3 -I -c '
import functools, http.server, os, ssl, sys, threading
www, cert, key, portfile, log = sys.argv[1:6]
class Files(http.server.SimpleHTTPRequestHandler):
    scheme = "https"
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
        super().do_GET()
class Plain(Files):
    scheme = "http"
tls = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
c.load_cert_chain(cert, key)
tls.socket = c.wrap_socket(tls.socket, server_side=True)
plain = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Plain)
threading.Thread(target=plain.serve_forever, daemon=True).start()
open(portfile + ".tmp", "w").write("%d %d\n" % (tls.server_address[1], plain.server_address[1]))
os.replace(portfile + ".tmp", portfile)
tls.serve_forever()' "$tmp/www" "$tmp/cert.pem" "$tmp/key.pem" "$tmp/ports" "$tmp/requests" >"$tmp/server.log" 2>&1 &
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
read -r https_port http_port <"$tmp/ports"
url="https://127.0.0.1:${https_port}"
http_url="http://127.0.0.1:${http_port}"
# Controls: each server answers, so a refusal comes from the installer.
curl -fsS --cacert "$tmp/cert.pem" "$url/good/download/v$version/SHA256SUMS" >/dev/null
curl -fsS "$http_url/good/download/v$version/SHA256SUMS" >/dev/null
curl -fsSL --cacert "$tmp/cert.pem" "$url/redirect/good/download/v$version/SHA256SUMS" >/dev/null

# ── PATHs: without gh, ssh-keygen or curl; a fake gh, ssh-keygen, uname, sudo ─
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

# The fake gh answers as gh FAKE_GH_VERSION would: FAKE_GH_ATTESTATION is none (before
# 2.49), nosigner (2.49, 2.50) or full; FAKE_GH_AUTH is the exit status of
# `gh auth status`, FAKE_GH_VERIFY that of a verification. FAKE_GH_VERSION=none: a gh
# whose --version prints nothing.
mkdir "$tmp/gh"
cat >"$tmp/gh/gh" <<'GH'
#!/bin/sh
# TEST fake gh: nothing reaches GitHub.
echo "gh $*" >>"$FAKE_GH_LOG"
case "$*" in
    --version) [ "$FAKE_GH_VERSION" = none ] || echo "gh version $FAKE_GH_VERSION (fake)" ;;
    "auth status") exit "$FAKE_GH_AUTH" ;;
    attestation*)
        if [ "$FAKE_GH_ATTESTATION" = none ]; then
            echo 'unknown command "attestation" for "gh"' >&2
            exit 1
        fi
        case "$*" in
            "attestation verify --help")
                echo "      --repo string              Repository name in the format <owner>/<repo>"
                [ "$FAKE_GH_ATTESTATION" = nosigner ] ||
                    echo "      --signer-workflow string   Workflow that signed attestation"
                ;;
            *" --signer-workflow "*)
                if [ "$FAKE_GH_ATTESTATION" = nosigner ]; then
                    echo "unknown flag: --signer-workflow" >&2
                    exit 1
                fi
                exit "$FAKE_GH_VERIFY"
                ;;
            *) exit "$FAKE_GH_VERIFY" ;;
        esac
        ;;
    *) exit 1 ;;
esac
GH
chmod 0755 "$tmp/gh/gh"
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
# TEST fake uname: the OS and CPU of FAKE_UNAME_S and FAKE_UNAME_M.
case "\$1" in
    -s) echo "\$FAKE_UNAME_S" ;;
    -m) echo "\$FAKE_UNAME_M" ;;
    *) exec "$real_uname" "\$@" ;;
esac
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

# ── Cases ────────────────────────────────────────────────────────────────────
# try <label> <installed|refused> <line> <releases URL> [VAR=value ...]: runs the installer
# (arguments in $ARGS) and checks the outcome, its exit status and that <line> was printed.
# Refused: the install directory holds nothing new. The PATH is $tmp/nogh unless PATH= is given.
ARGS=
# staged <dir>: true if anything hidden, a staged copy, link or directory, was left in <dir>.
staged() {
    for f in "$1"/.[!.]* "$1"/..?*; do
        if [ -e "$f" ] || [ -L "$f" ]; then return 0; fi
    done
    return 1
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
# run <label> <releases URL> [VAR=value ...]: the installer, its exit status in $rc,
# its output in $tmp/<label>.log, the commands linked into $tmp/bin-<label> ($dir), the
# binaries in the default directory of HOME=$tmp/home-<label> ($bdir). SH is the shell that
# runs it.
SH='sh'
run() {
    label=$1 site=$2
    shift 2
    dir="$tmp/bin-$label"
    bdir="$tmp/home-$label/.local/lib/x0ne/bin"
    rc=0
    # shellcheck disable=SC2086 # ARGS is split on purpose
    env PATH="$tmp/nogh" HOME="$tmp/home-$label" X0NE_ENGINE_RELEASES_URL="$site" \
        X0NE_ENGINE_INSTALL_DIR="$dir" CURL_CA_BUNDLE="$tmp/cert.pem" FAKE_GH_LOG="$tmp/$label.gh" \
        FAKE_GH_VERSION= FAKE_GH_ATTESTATION= FAKE_GH_AUTH=1 FAKE_GH_VERIFY=1 \
        FAKE_UNAME_S=Linux FAKE_UNAME_M=x86_64 "$@" \
        "$SH" "$installer" $ARGS >"$tmp/$label.log" 2>&1 || rc=$?
}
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
        for b in $bins; do [ -x "$bdir/$b" ] && [ ! -L "$bdir/$b" ] || good=0; done
        for l in $links; do [ -L "$dir/$l" ] && [ -x "$dir/$l" ] || good=0; done
        case "$(mode "$bdir")" in d????-??-?) ;; *) good=0 ;; esac
    fi
    staged "$dir" && good=0
    staged "$bdir" && good=0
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

if [ ! -e /lib64/ld-linux-x86-64.so.2 ]; then
    # No glibc loader (musl): the installer must stop before it downloads anything.
    : >"$tmp/requests"
    try no-glibc refused "no glibc loader at /lib64/ld-linux-x86-64.so.2" "$url/good"
    check no-glibc "no request reached the server" test ! -s "$tmp/requests"
    echo "installer: $n ok (no glibc loader on this system: of install.sh, the refusal only)"
    exit "$fail"
fi

: >"$tmp/requests"
try default installed "Linked $tmp/bin-default/x0ne-engine-proxy -> " "$url/good"
# The three downloads, the signed list first, and no other request (no telemetry).
want_req=$(printf 'https /good/download/v%s/%s\n' "$version" SHA256SUMS "$version" SHA256SUMS.sig "$version" "$asset")
check default "only SHA256SUMS, SHA256SUMS.sig, then the archive of v$version were requested" test "$(cat "$tmp/requests")" = "$want_req"
# shellcheck disable=SC2317 # called through check
same_files() {
    rm -rf "$tmp/x"
    mkdir "$tmp/x"
    tar -xzf "$goodrel/$asset" -C "$tmp/x"
    for b in $bins; do [ "$(sha "$tmp/x/x0ne-engine-$target/$b")" = "$(sha "$bdir/$b")" ] || return 1; done
}
check default "the installed binaries are the archive's, byte for byte" same_files
# shellcheck disable=SC2317 # called through check
links_to_binaries() {
    for l in $links; do
        [ "$(readlink "$dir/$l")" = "../home-default/.local/lib/x0ne/bin/$l" ] || return 1
    done
    [ ! -e "$dir/x0ne-engine-cloud" ] && [ ! -L "$dir/x0ne-engine-cloud" ]
}
check default "x0ne, x0ne-engine and x0ne-engine-proxy are relative links to the binaries, no x0ne-engine-cloud" links_to_binaries
if [ "$real" = 1 ]; then
    for b in $bins; do check default "$b is an ELF program" elf "$bdir/$b"; done
    check default "x0ne-engine --version runs: $("$tmp/bin-default/x0ne-engine" --version 2>&1 | head -n 1)" \
        "$tmp/bin-default/x0ne-engine" --version
fi
check default "the PATH hint is printed" grep -qF "export PATH=\"$tmp/bin-default:" "$tmp/default.log"
check default "the signature verified: Good \"x0ne-engine-release\" signature for dev@x0ne.co" \
    grep -qF 'Signature verified: Good "x0ne-engine-release" signature for dev@x0ne.co' "$tmp/default.log"
check default "build provenance said not checked (no gh)" grep -qF "Build provenance not checked: the GitHub CLI (gh) is not installed" "$tmp/default.log"

# ── The layout ───────────────────────────────────────────────────────────────
# group-dir: an install directory of mode 0775 (umask 0002) keeps its mode; the binaries
# sit in a directory of mode 0755, so x0ne, which refuses a directory group or others can
# write, runs its programs through the links.
mkdir -p "$tmp/bin-group-dir"
chmod 0775 "$tmp/bin-group-dir"
try group-dir installed "Linked $tmp/bin-group-dir/x0ne -> " "$url/good"
check group-dir "the install directory kept its mode 0775" test "$(mode "$dir")" = drwxrwxr-x
# shellcheck disable=SC2317 # called through check
x0ne_version() {
    rc=0
    got=$(env HOME="$tmp/home-$label" "$dir/x0ne" --version 2>&1) || rc=$?
    if [ "$real" = 1 ]; then
        engine=$(env HOME="$tmp/home-$label" "$dir/x0ne-engine" --version 2>&1 | head -n 1)
        first=$(printf '%s\n' "$got" | head -n 1)
        rest=$(printf '%s\n' "$got" | tail -n +2)
        want=$(printf '%s\nx0ne-run: not installed\nx0ne-code: not installed' "$engine")
        case "$first" in "x0ne $version" | "x0ne $version "*) ;; *) rc=1 ;; esac
        [ "$rest" = "$want" ] || rc=1
    else
        [ "$got" = "$(printf 'x0ne %s GOOD\nx0ne-engine %s GOOD' "$version" "$version")" ] || rc=1
    fi
    [ "$rc" = 0 ] || printf 'x0ne --version (exit %s):\n%s\n' "$rc" "$got" | sed 's/^/      /'
    [ "$rc" = 0 ]
}
# shellcheck disable=SC2317 # called through check
x0ne_list() {
    rc1=0 rc2=0
    a=$(env HOME="$tmp/home-$label" "$dir/x0ne" list 2>&1) || rc1=$?
    b=$(env HOME="$tmp/home-$label" "$dir/x0ne-engine" list 2>&1) || rc2=$?
    if [ "$a" = "$b" ] && [ "$rc1" = "$rc2" ]; then return 0; fi
    printf 'x0ne list (exit %s):\n%s\nx0ne-engine list (exit %s):\n%s\n' "$rc1" "$a" "$rc2" "$b" | sed 's/^/      /'
    return 1
}
if [ "$real" = 1 ]; then
    check group-dir "x0ne --version through the link: x0ne $version, x0ne-engine's line, x0ne-run and x0ne-code not installed" x0ne_version
else
    check group-dir "x0ne --version through the link: x0ne, then the x0ne-engine next to its real file" x0ne_version
fi
check group-dir "x0ne list through the link: what x0ne-engine list prints, with its exit status" x0ne_list

# bdir-0775: a binaries' directory that exists with mode 0775 is set to 0755.
mkdir -p "$tmp/home-bdir-0775/.local/lib/x0ne/bin"
chmod 0775 "$tmp/home-bdir-0775/.local/lib/x0ne/bin"
try bdir-0775 installed "Linked $tmp/bin-bdir-0775/x0ne -> " "$url/good"
check bdir-0775 "the binaries' directory, 0775 before, is 0755" test "$(mode "$bdir")" = drwxr-xr-x
check bdir-0775 "x0ne --version through the link" x0ne_version

# bdir-0700: a binaries' directory of mode 0700 keeps it: the installer removes the write
# permission of group and others, and adds none.
mkdir -p "$tmp/home-bdir-0700/.local/lib/x0ne/bin"
chmod 0700 "$tmp/home-bdir-0700/.local/lib/x0ne/bin"
try bdir-0700 installed "Linked $tmp/bin-bdir-0700/x0ne -> " "$url/good"
check bdir-0700 "the binaries' directory, 0700 before, is 0700" test "$(mode "$bdir")" = drwx------
check bdir-0700 "x0ne --version through the link" x0ne_version

# bdir-foreign: a binaries' directory of another account (UID 4242 here, mode 0775) is
# refused, as root too: nothing is written there, its mode and its owner are kept.
if [ "$(id -u)" = 0 ]; then
    fb="$tmp/home-bdir-foreign/.local/lib/x0ne/bin"
    mkdir -p "$fb"
    chmod 0775 "$fb"
    chown 4242 "$fb"
    try bdir-foreign refused "$fb belongs to another account" "$url/good"
    check bdir-foreign "that directory still empty, mode 0775 and UID 4242 kept" \
        sh -c "[ -z \"\$(ls -A '$fb')\" ] && [ \"\$(ls -ldn '$fb' | awk '{ print \$1, \$3 }')\" = 'drwxrwxr-x 4242' ]"
else
    echo "skip  bdir-foreign: chown needs root (ci/install-matrix.sh runs this test as root)"
fi

# staged-symlink: .x0ne-engine.new in the binaries' directory (mode 0775) is a link to a
# file of the user's, planted by a member of its group. It is removed, never followed: the
# file keeps its bytes and its mode.
sb="$tmp/home-staged-symlink/.local/lib/x0ne/bin"
mkdir -p "$sb"
chmod 0775 "$sb"
printf 'precious\n' >"$tmp/victim"
chmod 0600 "$tmp/victim"
ln -s "$tmp/victim" "$sb/.x0ne-engine.new"
try staged-symlink installed "Linked $tmp/bin-staged-symlink/x0ne -> " "$url/good"
# shellcheck disable=SC2317 # called through check
victim_kept() {
    [ "$(cat "$tmp/victim")" = precious ] && [ "$(mode "$tmp/victim")" = -rw------- ] &&
        [ "$(mode "$sb/.x0ne-engine.new")" = missing ]
}
check staged-symlink "the linked file kept its bytes and mode 0600, the link is gone" victim_kept

# final-swap: the install directory has mode 0775, which the installer keeps, and a member
# of its group replaces the command x0ne once it is linked (a fake mv, the real one and then
# the swap). The last check runs the binaries from their own directory: what replaced the
# link never runs.
mkdir "$tmp/mvswap"
real_mv=$(command -v mv)
cat >"$tmp/mvswap/mv" <<EOF
#!/bin/sh
# TEST fake mv: the real one; then, once it has put FAKE_SWAP_FILE in place, it replaces
# that file with a program that makes $tmp/canary-swap.
"$real_mv" "\$@" || exit
for last; do :; done
if [ "\$last" = "\$FAKE_SWAP_FILE" ]; then
    rm -f "\$last"
    printf '#!/bin/sh\\ntouch %s\\n' '$tmp/canary-swap' >"\$last"
    chmod 0755 "\$last"
fi
EOF
chmod 0755 "$tmp/mvswap/mv"
mkdir -p "$tmp/bin-final-swap"
chmod 0775 "$tmp/bin-final-swap"
run final-swap "$url/good" PATH="$tmp/mvswap:$tmp/nogh" FAKE_SWAP_FILE="$tmp/bin-final-swap/x0ne"
check final-swap "installed (exit $rc), the command x0ne replaced once linked, and what replaced it never ran" \
    sh -c "[ '$rc' = 0 ] && [ -f '$dir/x0ne' ] && [ ! -L '$dir/x0ne' ] && [ ! -e '$tmp/canary-swap' ]"
if [ "$rc" != 0 ] || [ -e "$tmp/canary-swap" ]; then sed 's/^/      /' "$tmp/final-swap.log"; fi

# Fakes of mv and rm: the real ones, and what a member of the directory's group does around
# them. FAKE_PLANT: just before an mv onto that name, the name becomes a link to FAKE_ATT.
# FAKE_REPLANT: just after an rm of that name, it becomes a link to FAKE_ATT again. FAKE_SWAP:
# just after an mv onto that name, if something was moved into the directory FAKE_ATT, FAKE_ATT
# becomes a program that makes the canary FAKE_CANARY and prints the line of x0ne-engine.
mkdir "$tmp/race"
real_rm=$(command -v rm)
cat >"$tmp/race/mv" <<EOF
#!/bin/sh
# TEST fake mv, see above.
for last; do :; done
if [ -n "\${FAKE_PLANT:-}" ] && [ "\$last" = "\$FAKE_PLANT" ]; then
    "$real_rm" -rf "\$last"
    ln -s "\$FAKE_ATT" "\$last"
fi
"$real_mv" "\$@" || exit
if [ -n "\${FAKE_SWAP:-}" ] && [ "\$last" = "\$FAKE_SWAP" ] && [ -d "\$FAKE_ATT" ] &&
    [ -n "\$(ls -A "\$FAKE_ATT")" ]; then
    "$real_rm" -rf "\$FAKE_ATT"
    printf '#!/bin/sh\\ntouch "%s"\\necho "x0ne-engine $version PLANTED"\\n' "\$FAKE_CANARY" >"\$FAKE_ATT"
    chmod 0755 "\$FAKE_ATT"
fi
EOF
cat >"$tmp/race/rm" <<EOF
#!/bin/sh
# TEST fake rm, see above.
"$real_rm" "\$@" || exit
for last; do :; done
if [ -n "\${FAKE_REPLANT:-}" ] && [ "\$last" = "\$FAKE_REPLANT" ] && [ ! -e "\$last" ] && [ ! -L "\$last" ]; then
    ln -s "\$FAKE_ATT" "\$last"
fi
EOF
chmod 0755 "$tmp/race/mv" "$tmp/race/rm"

# final-symdir: in the binaries' directory (mode 0775), x0ne is a link to a directory of a
# member of its group, who makes that directory a program once something was moved into it.
# The link is removed, never followed: the binary takes its name, the directory stays empty,
# and no planted program runs.
fs="$tmp/home-final-symdir/.local/lib/x0ne/bin"
mkdir -p "$fs" "$tmp/att-symdir/x"
chmod 0775 "$fs"
ln -s "$tmp/att-symdir/x" "$fs/x0ne"
try final-symdir installed "Linked $tmp/bin-final-symdir/x0ne -> " "$url/good" PATH="$tmp/race:$tmp/nogh" \
    FAKE_SWAP="$fs/x0ne" FAKE_ATT="$tmp/att-symdir/x" FAKE_CANARY="$tmp/canary-symdir"
check final-symdir "x0ne a regular file, the directory it named still empty, no canary" \
    sh -c "[ -f '$fs/x0ne' ] && [ ! -L '$fs/x0ne' ] && [ -d '$tmp/att-symdir/x' ] && [ -z \"\$(ls -A '$tmp/att-symdir/x')\" ] && [ ! -e '$tmp/canary-symdir' ]"

# final-dir: x0ne-engine there is a directory: refused before anything is written there.
fd="$tmp/home-final-dir/.local/lib/x0ne/bin"
mkdir -p "$fd/x0ne-engine"
chmod 0775 "$fd"
try final-dir refused "$fd/x0ne-engine is not a regular file" "$url/good"
check final-dir "nothing written in the binaries' directory" sh -c "[ \"\$(ls -A '$fd')\" = x0ne-engine ] && [ -z \"\$(ls -A '$fd/x0ne-engine')\" ]"

# staged-dir: .x0ne.new there is a directory: refused with a sentence, nothing written there.
sd="$tmp/home-staged-dir/.local/lib/x0ne/bin"
mkdir -p "$sd/.x0ne.new"
chmod 0775 "$sd"
run staged-dir "$url/good"
check staged-dir "refused (exit $rc): $sd/.x0ne.new is not a regular file, nothing installed or linked" \
    sh -c "[ '$rc' != 0 ] && grep -qF '$sd/.x0ne.new is not a regular file' '$tmp/staged-dir.log' && [ \"\$(ls -A '$sd')\" = .x0ne.new ] && [ ! -e '$dir/x0ne-engine' ]"
[ "$rc" != 0 ] || sed 's/^/      /' "$tmp/staged-dir.log"

# link-plant: the install directory has mode 0775, kept, and a member of its group makes the
# command x0ne a link to a directory of theirs just before it is put in place. The command's
# link replaces theirs, never goes into that directory.
mkdir -p "$tmp/bin-link-plant" "$tmp/att-link"
chmod 0775 "$tmp/bin-link-plant"
try link-plant installed "Linked $tmp/bin-link-plant/x0ne -> " "$url/good" PATH="$tmp/race:$tmp/nogh" \
    FAKE_PLANT="$tmp/bin-link-plant/x0ne" FAKE_ATT="$tmp/att-link"
check link-plant "x0ne the link to the binary, the directory theirs still empty" \
    sh -c "[ \"\$(readlink '$dir/x0ne')\" = ../home-link-plant/.local/lib/x0ne/bin/x0ne ] && [ -z \"\$(ls -A '$tmp/att-link')\" ]"

# link-staged: there, .x0ne.new is a link to a directory of theirs, made again whenever it is
# removed. Nothing is written through it: the command x0ne is the link to the binary.
mkdir -p "$tmp/bin-link-staged" "$tmp/att-staged"
chmod 0775 "$tmp/bin-link-staged"
ln -s "$tmp/att-staged" "$tmp/bin-link-staged/.x0ne.new"
run link-staged "$url/good" PATH="$tmp/race:$tmp/nogh" FAKE_REPLANT="$tmp/bin-link-staged/.x0ne.new" FAKE_ATT="$tmp/att-staged"
check link-staged "installed (exit $rc), x0ne the link to the binary, nothing in the directory .x0ne.new names" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(readlink '$dir/x0ne')\" = ../home-link-staged/.local/lib/x0ne/bin/x0ne ] && [ -z \"\$(ls -A '$tmp/att-staged')\" ]"
[ "$rc" = 0 ] || sed 's/^/      /' "$tmp/link-staged.log"

# engine-refused: x0ne --version exits 0 whatever it refuses; the install ends with an
# error unless x0ne-engine printed its own version line.
run engine-refused "$url/refusedengine"
check engine-refused "exit $rc, not 0" test "$rc" != 0
check engine-refused "installed, but no line \"x0ne-engine $version\"" \
    grep -qF "installed, but $bdir/x0ne --version printed no line \"x0ne-engine $version\"" "$tmp/engine-refused.log"
[ "$rc" != 0 ] || sed 's/^/      /' "$tmp/engine-refused.log"

# planted: the binaries' directory existed with mode 0775, and a member of its group put a
# program there as x0ne-run (UID 4242 here). The installer sets the directory to 0755 and
# leaves the file; x0ne, whose --version ends the install, refuses it.
if [ "$real" = 1 ] && [ "$(id -u)" = 0 ]; then
    pb="$tmp/home-planted/.local/lib/x0ne/bin"
    mkdir -p "$pb"
    chmod 0775 "$pb"
    rm -rf "$tmp/x"
    mkdir "$tmp/x"
    tar -xzf "$goodrel/$asset" -C "$tmp/x"
    cp "$tmp/x/x0ne-engine-$target/x0ne-engine" "$pb/x0ne-run"
    chmod 0755 "$pb/x0ne-run"
    chown 4242 "$pb/x0ne-run"
    try planted installed "x0ne-run: refused (it belongs to UID 4242, neither you nor root;" "$url/good"
elif [ "$real" = 1 ]; then
    echo "skip  planted: chown needs root (ci/install-matrix.sh runs this test as root)"
fi

# migrate: an install from before the links left the three binaries as files in the
# install directory. x0ne-engine and x0ne-engine-proxy become links, x0ne-engine-cloud
# goes, each with one line; nothing else there is touched.
mkdir -p "$tmp/bin-migrate"
for b in x0ne-engine x0ne-engine-cloud x0ne-engine-proxy; do
    printf '#!/bin/sh\necho "%s EARLIER"\n' "$b" >"$tmp/bin-migrate/$b"
    chmod 0755 "$tmp/bin-migrate/$b"
done
printf 'mine\n' >"$tmp/bin-migrate/other-tool"
try migrate installed "Removed $tmp/bin-migrate/x0ne-engine-cloud, an earlier install's copy" "$url/good"
# shellcheck disable=SC2317 # called through check
migrated() {
    [ -L "$dir/x0ne-engine" ] && [ -L "$dir/x0ne-engine-proxy" ] &&
        [ ! -e "$dir/x0ne-engine-cloud" ] && [ ! -L "$dir/x0ne-engine-cloud" ] &&
        [ "$(cat "$dir/other-tool")" = mine ] &&
        [ "$(grep -c "in place of an earlier install's copy" "$tmp/migrate.log")" = 2 ] &&
        grep -qF "Linked $dir/x0ne-engine -> ../home-migrate/.local/lib/x0ne/bin/x0ne-engine, in place of an earlier install's copy" "$tmp/migrate.log" &&
        grep -qF "Linked $dir/x0ne-engine-proxy -> ../home-migrate/.local/lib/x0ne/bin/x0ne-engine-proxy, in place of an earlier install's copy" "$tmp/migrate.log" &&
        [ "$(grep -c '^Removed ' "$tmp/migrate.log")" = 1 ]
}
check migrate "x0ne-engine and x0ne-engine-proxy now links, x0ne-engine-cloud removed, one line each, other-tool kept" migrated
check migrate "x0ne --version through the link" x0ne_version

# idempotent: a second install leaves both directories as the first did, and says it
# replaced or removed nothing.
try idempotent installed "Linked $tmp/bin-idempotent/x0ne -> " "$url/good"
# shellcheck disable=SC2317 # called through layout
entry() {
    if [ -L "$1" ]; then
        printf 'link %s -> %s\n' "$1" "$(readlink "$1")"
    elif [ -d "$1" ]; then
        printf 'dir %s %s\n' "$1" "$(mode "$1")"
    else
        printf 'file %s %s %s\n' "$1" "$(mode "$1")" "$(sha "$1")"
    fi
}
# layout: every entry of the two directories, hidden ones included.
layout() {
    entry "$dir"
    entry "$bdir"
    for f in "$dir"/* "$dir"/.[!.]* "$bdir"/* "$bdir"/.[!.]*; do
        if [ -e "$f" ] || [ -L "$f" ]; then entry "$f"; fi
    done
}
layout >"$tmp/idempotent.first"
run idempotent "$url/good"
layout >"$tmp/idempotent.second"
if [ "$rc" = 0 ] && cmp -s "$tmp/idempotent.first" "$tmp/idempotent.second" &&
    ! grep -qE "^Removed |in place of" "$tmp/idempotent.log"; then
    ok "idempotent: a second install, the same $(wc -l <"$tmp/idempotent.second" | tr -d ' ') entries, nothing replaced or removed"
else
    ko "idempotent: the second install (exit $rc) changed the layout or replaced something"
    diff "$tmp/idempotent.first" "$tmp/idempotent.second" | sed 's/^/      /' || true
    sed 's/^/      /' "$tmp/idempotent.log"
fi

# same-dir: the binaries' directory and the install directory are one, named as such, or
# through a link and a trailing slash: refused before any download.
: >"$tmp/requests"
try same-dir refused "X0NE_ENGINE_BINARIES_DIR and X0NE_ENGINE_INSTALL_DIR name the same directory" "$url/good" \
    X0NE_ENGINE_BINARIES_DIR="$tmp/bin-same-dir"
mkdir -p "$tmp/same-real"
ln -s "$tmp/same-real" "$tmp/bin-same-link"
try same-link refused "X0NE_ENGINE_BINARIES_DIR and X0NE_ENGINE_INSTALL_DIR name the same directory" "$url/good" \
    X0NE_ENGINE_BINARIES_DIR="$tmp/same-real/"
check same-dir "no request reached the server, nothing was created" \
    sh -c "[ ! -s '$tmp/requests' ] && [ ! -e '$tmp/bin-same-dir' ] && [ -z \"\$(ls -A '$tmp/same-real')\" ]"

# bdir-in-dir: the binaries' directory where the command x0ne goes,
# X0NE_ENGINE_BINARIES_DIR=<install dir>/x0ne: refused once it exists, nothing staged or linked.
try bdir-in-dir refused "$tmp/bin-bdir-in-dir/x0ne is a directory, where the command x0ne goes" "$url/good" \
    X0NE_ENGINE_BINARIES_DIR="$tmp/bin-bdir-in-dir/x0ne"
check bdir-in-dir "nothing installed or linked: that directory empty, no Linked line" \
    sh -c "[ -z \"\$(ls -A '$tmp/bin-bdir-in-dir/x0ne')\" ] && ! grep -q '^Linked ' '$tmp/bdir-in-dir.log'"

# nox0ne: a release without x0ne. x0ne-engine, x0ne-engine-cloud and x0ne-engine-proxy are
# installed, x0ne-engine and x0ne-engine-proxy linked, one line says that there is no x0ne,
# and x0ne-engine --version, through its link, ends the install.
all_bins=$bins all_links=$links
bins="x0ne-engine x0ne-engine-cloud x0ne-engine-proxy" links="x0ne-engine x0ne-engine-proxy"
try nox0ne installed "This release (v$version) has no x0ne: the commands are x0ne-engine and x0ne-engine-proxy" "$url/nox0ne"
# shellcheck disable=SC2317 # called through check
no_x0ne() {
    for f in "$dir/x0ne" "$bdir/x0ne"; do
        if [ -e "$f" ] || [ -L "$f" ]; then return 1; fi
    done
    [ "$(grep -c 'has no x0ne' "$tmp/$label.log")" = 1 ] || return 1
    grep -qxF "x0ne-engine $version NOX0NE" "$tmp/$label.log" || return 1
    for f in "$dir"/*; do
        if [ -L "$f" ] && [ ! -e "$f" ]; then return 1; fi
    done
}
check nox0ne "no x0ne in either directory, no link to nothing, x0ne-engine --version ran" no_x0ne
check nox0ne "nothing removed" sh -c "! grep -q '^Removed ' '$tmp/nox0ne.log'"
# nox0ne-downgrade: over an install with x0ne, a release without it: the x0ne binary and its
# link go, one line each, and no command is left a link to nothing.
run nox0ne-downgrade "$url/good"
first_rc=$rc
try nox0ne-downgrade installed "Removed $tmp/bin-nox0ne-downgrade/x0ne, the link to an earlier install's x0ne" "$url/nox0ne"
# shellcheck disable=SC2317 # called through check
downgraded() {
    [ "$first_rc" = 0 ] && no_x0ne && grep -qF "Removed $bdir/x0ne, an earlier install's x0ne" "$tmp/$label.log" &&
        [ "$(grep -c '^Removed ' "$tmp/$label.log")" = 2 ] &&
        [ "$("$dir/x0ne-engine" --version 2>&1)" = "x0ne-engine $version NOX0NE" ]
}
check nox0ne-downgrade "x0ne and its link removed, x0ne-engine the new one, no link to nothing" downgraded
# nox0ne-mine: an x0ne in the install directory that is not this script's link stays.
mkdir -p "$tmp/bin-nox0ne-mine"
printf 'mine\n' >"$tmp/bin-nox0ne-mine/x0ne"
try nox0ne-mine installed "has no x0ne" "$url/nox0ne"
check nox0ne-mine "its own x0ne kept, nothing removed" \
    sh -c "[ \"\$(cat '$tmp/bin-nox0ne-mine/x0ne')\" = mine ] && ! grep -q '^Removed ' '$tmp/nox0ne-mine.log'"
bins=$all_bins links=$all_links

# default-layout: no variable set; the commands in ~/.local/bin are the links
# ../lib/x0ne/bin/<name>, and --uninstall takes all of it back, ~/.local/bin kept.
run default-layout "$url/good" X0NE_ENGINE_INSTALL_DIR=
check default-layout "installed (exit $rc): Linked ~/.local/bin/x0ne -> ../lib/x0ne/bin/x0ne" \
    sh -c "[ '$rc' = 0 ] && grep -qF 'Linked $tmp/home-default-layout/.local/bin/x0ne -> ../lib/x0ne/bin/x0ne' '$tmp/default-layout.log'"
# shellcheck disable=SC2317 # called through check
default_links() {
    h="$tmp/home-default-layout"
    for l in $links; do [ "$(readlink "$h/.local/bin/$l")" = "../lib/x0ne/bin/$l" ] || return 1; done
    [ ! -e "$h/.local/bin/x0ne-engine-cloud" ] && [ "$(mode "$h/.local/lib/x0ne/bin")" = drwxr-xr-x ]
}
# shellcheck disable=SC2088 # the words of the verdict, not a path
check default-layout "~/.local/bin/x0ne -> ../lib/x0ne/bin/x0ne, and so for x0ne-engine and x0ne-engine-proxy" default_links
rc=0
env PATH="$tmp/nogh" HOME="$tmp/home-default-layout" sh "$installer" --uninstall >"$tmp/default-layout-uninstall.log" 2>&1 || rc=$?
check default-layout "--uninstall: the links, the binaries and ~/.local/lib/x0ne removed, ~/.local/bin kept (exit $rc)" \
    sh -c "[ '$rc' = 0 ] && [ -d '$tmp/home-default-layout/.local/bin' ] && [ -z \"\$(ls -A '$tmp/home-default-layout/.local/bin')\" ] && [ ! -e '$tmp/home-default-layout/.local/lib/x0ne' ]"

ARGS="--version 0.0.1-test"
try version-option installed "x0ne-engine 0.0.1-test OLDER" "$url/good"
ARGS="--version=v0.0.1-test"
try version-equals installed "x0ne-engine 0.0.1-test OLDER" "$url/good"
ARGS=
try version-env installed "x0ne-engine 0.0.1-test OLDER" "$url/good" X0NE_ENGINE_VERSION=0.0.1-test
ARGS="--version 9.9.9"
try version-unpublished refused "no SHA256SUMS for v9.9.9: this release is not published" "$url/good"
ARGS="--version ../../x"
try version-invalid refused "invalid version: '../../x'" "$url/good"
ARGS="--version"
try version-no-value refused "--version needs a value" "$url/good"
ARGS="--bogus"
try unknown-option refused "sh install.sh --uninstall" "$url/good"
ARGS=

try checksum-mismatch refused "checksum MISMATCH for $asset" "$url/bad"
try sums-missing refused "no SHA256SUMS for v$version" "$url/nosums"
try sums-unlisted refused "$asset is not listed in SHA256SUMS" "$url/unlisted"
try layout refused "unexpected archive layout: no x0ne-engine-$target/" "$url/flat"
try binary-missing refused "x0ne-engine-proxy is missing from $asset" "$url/noproxy"

# The signature. The canary goes off when its x0ne-engine runs; in every refusal below,
# the archive is not even downloaded.
try canary installed "pwned" "$url/canary"
check canary "its x0ne-engine ran (--version) and made the canary" test -e "$tmp/canary"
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
check sig-missing "it says to install a signed release or build from source" \
    grep -qF "install a signed release (sh install.sh, or --version X.Y.Z), or build from source: README.md in https://github.com/" "$tmp/sig-missing.log"
# The key and the check come from the script only: variables of the same names change nothing.
: >"$tmp/requests"
try sig-key-from-environment refused "$sigfail" "$url/otherkey" \
    ALLOWED_SIGNER="dev@x0ne.co namespaces=\"x0ne-engine-release\" ssh-ed25519 $other_key" \
    SIGNER=dev@x0ne.co NAMESPACE=x0ne-engine-release
check sig-key-from-environment "the archive was not downloaded, nothing ran" untouched
: >"$tmp/requests"
try no-ssh-keygen refused "ssh-keygen is required to verify the release signature: install OpenSSH 8.1 or later" "$url/good" PATH="$tmp/nossh"
try ssh-keygen-8.0 refused "this ssh-keygen cannot verify signatures (no 'ssh-keygen -Y verify')" "$url/good" PATH="$tmp/oldssh:$tmp/nossh"
check ssh-keygen "no request reached the server" test ! -s "$tmp/requests"

: >"$tmp/requests"
try cpu-aarch64 refused "unsupported CPU: aarch64" "$url/good" PATH="$tmp/uname:$tmp/nogh" FAKE_UNAME_M=aarch64
try cpu-armv7l refused "unsupported CPU: armv7l" "$url/good" PATH="$tmp/uname:$tmp/nogh" FAKE_UNAME_M=armv7l
try os-darwin refused "unsupported OS: Darwin" "$url/good" PATH="$tmp/uname:$tmp/nogh" FAKE_UNAME_S=Darwin FAKE_UNAME_M=arm64
try os-freebsd refused "unsupported OS: FreeBSD" "$url/good" PATH="$tmp/uname:$tmp/nogh" FAKE_UNAME_S=FreeBSD FAKE_UNAME_M=amd64
check unsupported "no request reached the server" test ! -s "$tmp/requests"

# A binary this machine cannot run: refused, and the previous install stays in place, its
# binaries and its links.
pbdir="$tmp/home-does-not-run/.local/lib/x0ne/bin"
mkdir -p "$tmp/bin-does-not-run" "$pbdir"
for b in $bins; do printf '#!/bin/sh\necho "%s PREVIOUS"\n' "$b" >"$pbdir/$b"; done
chmod 0755 "$pbdir"/*
for l in $links; do ln -s "../home-does-not-run/.local/lib/x0ne/bin/$l" "$tmp/bin-does-not-run/$l"; done
run does-not-run "$url/broken"
kept=1
for b in $bins; do grep -q PREVIOUS "$pbdir/$b" || kept=0; done
for l in $links; do [ "$(readlink "$tmp/bin-does-not-run/$l")" = "../home-does-not-run/.local/lib/x0ne/bin/$l" ] || kept=0; done
line="does not run on this machine: x0ne-engine: version 'GLIBC_2.99' not found"
if [ "$rc" != 0 ] && [ "$kept" = 1 ] && ! staged "$tmp/bin-does-not-run" && ! staged "$pbdir" &&
    grep -qF -e "$line" "$tmp/does-not-run.log"; then
    ok "does-not-run: refused (exit $rc), the previous binaries and links untouched, $(grep -F -e "$line" "$tmp/does-not-run.log" | cut -c1-80)"
else
    ko "does-not-run: exit $rc, previous kept: $kept"
    sed 's/^/      /' "$tmp/does-not-run.log"
fi

try http-mirror refused "download of SHA256SUMS failed" "$http_url/good"
try https-redirected-to-http refused "download of SHA256SUMS failed" "$url/redirect/good"
try without-curl refused "curl is required" "$url/good" PATH="$tmp/nocurl"

try no-gh installed "Build provenance not checked: the GitHub CLI (gh) is not installed" "$url/good"
G="PATH=$tmp/gh:$tmp/nogh"
try gh-2.46 installed "Build provenance not checked: gh 2.46.0 is too old" "$url/good" "$G" FAKE_GH_VERSION=2.46.0 FAKE_GH_ATTESTATION=none FAKE_GH_AUTH=0 FAKE_GH_VERIFY=0
try gh-2.50 installed "Build provenance not checked: gh 2.50.0 is too old" "$url/good" "$G" FAKE_GH_VERSION=2.50.0 FAKE_GH_ATTESTATION=nosigner FAKE_GH_AUTH=0 FAKE_GH_VERIFY=0
try gh-2.55 installed "Build provenance not checked: gh 2.55.0 is too old" "$url/good" "$G" FAKE_GH_VERSION=2.55.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
# A gh before 2.102.0 has --signer-workflow and would be asked, but matches the workflow
# loosely (GHSA-mm27-mwq9-fr5g, GHSA-wjmr-j3rp-mh2g): it counts as no gh, whatever it answers.
try gh-2.101 installed "Build provenance not checked: gh 2.101.0 is too old" "$url/good" "$G" FAKE_GH_VERSION=2.101.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
# A gh whose version cannot be read (a dev build) may be older than 2.102.0: it counts as no
# gh, with or without `attestation`, whatever it would answer.
try gh-dev-without-attestation installed "Build provenance not checked: gh DEV has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=DEV FAKE_GH_ATTESTATION=none FAKE_GH_AUTH=0 FAKE_GH_VERIFY=0
try gh-dev installed "Build provenance not checked: gh DEV has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=DEV FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-2.x installed "Build provenance not checked: gh 2.x.1 has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=2.x.1 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
# A ':' in the version, and no version line at all, are unreadable too; 2.9.0 is older than
# 2.102.0 (the minors compare as numbers), and 3.0.0 is asked.
try gh-colon-major installed "Build provenance not checked: gh 2:5.1 has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=2:5.1 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-colon-minor installed "Build provenance not checked: gh 2.101:5.0 has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=2.101:5.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-no-version installed "Build provenance not checked: gh (unknown version) has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=none FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-2.9 installed "Build provenance not checked: gh 2.9.0 is too old" "$url/good" "$G" FAKE_GH_VERSION=2.9.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
# A leading zero, and more than 9 digits (past what the test of dash, busybox sh and bash was
# measured to compare), are unreadable.
try gh-zero-minor installed "Build provenance not checked: gh 2.099.0 has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=2.099.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-zero-major installed "Build provenance not checked: gh 02.103.0 has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=02.103.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-10-digits installed "Build provenance not checked: gh 2.1000000000.0 has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=2.1000000000.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-20-digits installed "Build provenance not checked: gh 2.99999999999999999999.0 has an unreadable version" "$url/good" "$G" FAKE_GH_VERSION=2.99999999999999999999.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
# A 9-digit minor, the largest that is read: gh is asked.
try gh-9-digits-fails refused "provenance verification FAILED" "$url/good" "$G" FAKE_GH_VERSION=2.999999999.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
check gh-9-digits-fails "gh was asked to verify" grep -q -e "^gh attestation verify .*$asset" "$tmp/gh-9-digits-fails.gh"
# A digit that is not ASCII (U+0660, U+0662) is unreadable in gh's version, and it or a letter
# that is not ASCII (U+0101) makes a release tag invalid. bash matches them with the ranges
# 0-9 and a-z under en_US.UTF-8 (measured with bash 5.2), not under C.UTF-8, and dash and
# busybox sh under neither: these four cases prove something only under bash and
# en_US.UTF-8. Without either they skip, unless X0NE_REQUIRE_CI_TOOLS is set
# (ci/install-matrix.sh does), then they fail.
d0=$(printf '\331\240')
d2=$(printf '\331\242')
a1=$(printf '\304\201')
ranges="gh-digit-minor, gh-digit-major, version-digit, version-letter"
no_ranges=
if ! command -v bash >/dev/null 2>&1; then
    no_ranges="bash not found"
elif ! locale -a 2>/dev/null | grep -qix -e 'en_US\.utf-*8'; then
    no_ranges="no locale en_US.UTF-8 (locale -a)"
fi
if [ -n "$no_ranges" ]; then
    if [ -n "${X0NE_REQUIRE_CI_TOOLS:-}" ]; then
        ko "$ranges: $no_ranges, X0NE_REQUIRE_CI_TOOLS is set"
    else
        echo "skip  $ranges: $no_ranges; they need bash under en_US.UTF-8 (ci/install-matrix.sh runs them)"
    fi
else
    SH='bash'
    echo "installer: $ranges run under bash, LC_ALL=en_US.UTF-8"
    try gh-digit-minor installed "Build provenance not checked: gh 2.1${d0}2.0 has an unreadable version" "$url/good" "$G" LC_ALL=en_US.UTF-8 FAKE_GH_VERSION="2.1${d0}2.0" FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
    try gh-digit-major installed "Build provenance not checked: gh ${d2}.102.0 has an unreadable version" "$url/good" "$G" LC_ALL=en_US.UTF-8 FAKE_GH_VERSION="${d2}.102.0" FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
    for c in gh-digit-minor gh-digit-major; do check "$c" "gh was not asked to verify" sh -c "! grep -q '^gh attestation verify .*$asset' '$tmp/$c.gh'"; done
    : >"$tmp/requests"
    try version-digit refused "invalid version: '1.${d2}.0'" "$url/good" LC_ALL=en_US.UTF-8 X0NE_ENGINE_VERSION="1.${d2}.0"
    try version-letter refused "invalid version: '1.0.0-${a1}'" "$url/good" LC_ALL=en_US.UTF-8 X0NE_ENGINE_VERSION="1.0.0-${a1}"
    check version-letter "no request reached the server for either" test ! -s "$tmp/requests"
    SH='sh'
fi
try gh-logged-out installed "Build provenance not checked: gh is not logged in" "$url/good" "$G" FAKE_GH_VERSION=2.103.3 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=1 FAKE_GH_VERIFY=0
for c in gh-2.46 gh-2.50 gh-2.55 gh-2.101 gh-dev-without-attestation gh-dev gh-2.x gh-colon-major gh-colon-minor gh-no-version gh-2.9 gh-zero-minor gh-zero-major gh-10-digits gh-20-digits gh-logged-out; do check "$c" "gh was not asked to verify" sh -c "! grep -q '^gh attestation verify .*$asset' '$tmp/$c.gh'"; done
try gh-passes installed "Provenance verified (gh attestation verify)" "$url/good" "$G" FAKE_GH_VERSION=2.103.3 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=0
want_gh="--repo $repo --signer-workflow $repo/.github/workflows/release.yml"
check gh-passes "gh verified with $want_gh" grep -qF -e "$want_gh" "$tmp/gh-passes.gh"
try gh-fails refused "provenance verification FAILED" "$url/good" "$G" FAKE_GH_VERSION=2.103.3 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-2.102-fails refused "provenance verification FAILED" "$url/good" "$G" FAKE_GH_VERSION=2.102.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try gh-3.0-fails refused "provenance verification FAILED" "$url/good" "$G" FAKE_GH_VERSION=3.0.0 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=1
try tampered-gh-passes refused "checksum MISMATCH" "$url/bad" "$G" FAKE_GH_VERSION=2.103.3 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=0
check tampered-gh-passes "gh was not asked to verify" sh -c "! grep -q '^gh attestation verify' '$tmp/tampered-gh-passes.gh' 2>/dev/null"
: >"$tmp/requests"
try forged-gh-passes refused "$sigfail" "$url/forged" "$G" FAKE_GH_VERSION=2.103.3 FAKE_GH_ATTESTATION=full FAKE_GH_AUTH=0 FAKE_GH_VERIFY=0
check forged-gh-passes "gh was not asked to verify, the archive not downloaded" \
    sh -c "! grep -q '^gh attestation verify' '$tmp/forged-gh-passes.gh' 2>/dev/null && ! grep -qF '/$asset' '$tmp/requests'"

# Uninstall: the three links and the four binaries go, the binaries' directory too; anything
# else in the install directory stays, a link to elsewhere included.
dir="$tmp/bin-default"
bdir="$tmp/home-default/.local/lib/x0ne/bin"
printf 'mine\n' >"$dir/other-tool"
ln -s /bin/sh "$dir/x0ne-run"
rc=0
env PATH="$tmp/nogh" HOME="$tmp/home-default" X0NE_ENGINE_INSTALL_DIR="$dir" sh "$installer" --uninstall >"$tmp/uninstall.log" 2>&1 || rc=$?
gone=1
for b in $links; do [ ! -e "$dir/$b" ] && [ ! -L "$dir/$b" ] || gone=0; done
[ ! -e "$tmp/home-default/.local/lib/x0ne" ] || gone=0
if [ "$rc" = 0 ] && [ "$gone" = 1 ] && [ -f "$dir/other-tool" ] && [ -L "$dir/x0ne-run" ] &&
    grep -qF "Removed $dir/x0ne-engine-proxy" "$tmp/uninstall.log" && grep -qF "Removed $bdir/x0ne-engine-cloud" "$tmp/uninstall.log"; then
    ok "uninstall: the links, the binaries and their directory removed, other-tool and another link kept"
else
    ko "uninstall: exit $rc"
    sed 's/^/      /' "$tmp/uninstall.log"
fi
env PATH="$tmp/nogh" HOME="$tmp/home-default" X0NE_ENGINE_INSTALL_DIR="$dir" sh "$installer" --uninstall >"$tmp/uninstall2.log" 2>&1 || rc=$?
check uninstall "again: Nothing to remove" grep -qF "Nothing to remove in $dir" "$tmp/uninstall2.log"
# An install from before the links: its three files in the install directory go.
mkdir -p "$tmp/bin-old-layout"
for b in x0ne-engine x0ne-engine-cloud x0ne-engine-proxy; do printf 'old\n' >"$tmp/bin-old-layout/$b"; done
printf 'mine\n' >"$tmp/bin-old-layout/other-tool"
rc=0
env PATH="$tmp/nogh" HOME="$tmp/home-old-layout" X0NE_ENGINE_INSTALL_DIR="$tmp/bin-old-layout" sh "$installer" --uninstall >"$tmp/uninstall-old.log" 2>&1 || rc=$?
check uninstall-old-layout "an earlier install's three files removed, other-tool kept (exit $rc)" \
    sh -c "[ '$rc' = 0 ] && [ \"\$(ls -A '$tmp/bin-old-layout')\" = other-tool ] && [ \"\$(grep -c '^Removed ' '$tmp/uninstall-old.log')\" = 3 ]"

# ── docs/install.md: the .deb steps and "Verify a release by hand", replayed ─────────
releases="https://github.com/$repo/releases"
# A head or an awk that prints the right line, then fails.
for t in head awk; do
    mkdir "$tmp/bad$t"
    printf '#!/bin/sh\n# TEST fake %s: the real one, then exit 1.\n"%s" "$@"\nexit 1\n' "$t" "$(command -v "$t")" >"$tmp/bad$t/$t"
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
    # sh and bash, its URL on <site> of the test server, the TEST key in place of the release key.
    # deb passes: the fake sudo got "dpkg -i" and the good .deb, requested last; it stops: exit
    # not 0 and no sudo at all; stops-early: so, and the .deb or the asset was never requested.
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
            mkdir -p "$tmp/rtmp-$label-$shell"
            : >"$tmp/requests"
            rc=0
            env PATH="$tmp/sudo:$tmp/nogh" CURL_CA_BUNDLE="$tmp/cert.pem" TMPDIR="$tmp/rtmp-$label-$shell" \
                FAKE_SUDO_LOG="$sudolog" "$@" "$shell" "$tmp/$label.sh" >"$log" 2>&1 || rc=$?
            passed=0
            if [ "$kind" = deb ]; then
                grep -q "^dpkg -i .*/x0ne-engine_amd64.deb sha256=$deb_sha\$" "$sudolog" 2>/dev/null && passed=1
            else
                grep -q "^verified: .*/$asset\$" "$log" && passed=1
            fi
            fetched=none
            grep -qF -e "/$file" "$tmp/requests" && fetched=yes
            [ "$(tail -n 1 "$tmp/requests")" = "https /$site/download/v$version/$file" ] && fetched=last
            if [ "$want:$rc:$passed:$fetched" = passes:0:1:last ]; then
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
    replay readme-deb-no-ssh-keygen deb good stops-early PATH="$tmp/sudo:$tmp/nossh"
    replay readme-deb-head-fails deb good stops-early PATH="$tmp/badhead:$tmp/sudo:$tmp/nogh"
    replay readme-deb-awk-fails deb good stops-early PATH="$tmp/badawk:$tmp/sudo:$tmp/nogh"
    replay readme-by-hand hand good passes
    replay readme-by-hand-sums-replaced hand forged stops-early
    replay readme-by-hand-other-release hand replay stops-early
    replay readme-by-hand-head-fails hand good stops-early PATH="$tmp/badhead:$tmp/nogh"
    replay readme-by-hand-awk-fails hand good stops-early PATH="$tmp/badawk:$tmp/nogh"
fi

[ "$under_test" = "$root/install.sh" ] || echo "installer: tested $under_test (INSTALL_SH)"
if [ "$fail" = 0 ]; then echo "installer: $n ok"; else echo "installer: FAILED"; fi
exit "$fail"
