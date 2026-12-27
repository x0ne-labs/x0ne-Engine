#!/usr/bin/env bash
# Tests of x0ne-proxy's release tooling: ci/proxy-pack.sh on small static binaries built here
# (cc -static), scripts/proxy-sbom.py and scripts/proxy-release-notes.py on fixtures, and
# scripts/proxy-release.sh against a fake container runtime that builds nothing and runs the
# real ci/proxy-pack.sh. No container, no cargo, no network. The build itself
# (ci/proxy-build.sh) is proven by a real run of scripts/proxy-release.sh, not here.
# Run by ci/tests/ci-sh.sh, or by hand. Needs cc with a static libc, binutils and python3;
# without them it says so and skips, unless X0NE_REQUIRE_CI_TOOLS is set (ci/inside.sh does).
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
PACK=$SRC/ci/proxy-pack.sh
REL=$SRC/scripts/proxy-release.sh
SBOM=$SRC/scripts/proxy-sbom.py
NOTES=$SRC/scripts/proxy-release-notes.py
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
FAILS=0
pass() { printf 'ok    %s\n' "$1"; }
fail() { printf 'FAIL  %s: %s\n' "$1" "$2"; FAILS=$((FAILS + 1)); }
for f in "$PACK" "$REL" "$SBOM" "$NOTES" "$SRC/ci/proxy-build.sh"; do
  [ -f "$f" ] || { fail "tooling" "no ${f#"$SRC"/}"; echo "$FAILS failed"; exit 1; }
done
for t in cc readelf objcopy strip python3 tar gzip; do
  command -v "$t" >/dev/null && continue
  if [ -n "${X0NE_REQUIRE_CI_TOOLS:-}" ]; then echo "FAIL  proxy-release: $t not found, X0NE_REQUIRE_CI_TOOLS is set"; exit 1; fi
  echo "skip  proxy-release: $t not found"; exit 0
done

VERSION=$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$SRC/Cargo.toml" | head -n 1)
TARGET=x86_64-unknown-linux-musl
NAME=x0ne-proxy-$TARGET
EPOCH=1766400000
COMMIT=0123456789abcdef0123456789abcdef01234567
IMAGE=docker.io/library/rust@sha256:0000000000000000000000000000000000000000000000000000000000000000

# bin <file> [<version>] [<extra string>] [<cc flag>...]: a stand-in for the binary: static,
# with symbols and a build-id, it says "x0ne-proxy <version>" and holds <extra string>.
bin() {
  local out=$1 v=${2:-$VERSION} extra=${3:-plain}
  shift; shift || true; shift || true
  cat > "$T/p.c" <<C
#include <stdio.h>
const char *extra = "$extra";
int main(void) { printf("x0ne-proxy $v\n"); return extra[0] == 0; }
C
  if [ $# = 0 ]; then set -- -static; fi
  # The fixture's own directory stays out of its debug information: the pack refuses such paths.
  (cd "$T" && cc -g -O1 -fdebug-prefix-map="$T"=fixture -o "$out" p.c -Wl,--build-id=sha1 "$@")
}
mkdir -p "$T/bins"
if ! bin "$T/bins/probe" 2> "$T/cc.err"; then
  if [ -n "${X0NE_REQUIRE_CI_TOOLS:-}" ]; then echo "FAIL  proxy-release: cc -static: $(head -c 200 "$T/cc.err")"; exit 1; fi
  echo "skip  proxy-release: cc builds no static binary"; exit 0
fi

# builds <case> <binary 1> <binary 2>: two target directories as ci/proxy-build.sh leaves them.
builds() {
  local c=$T/$1 n
  for n in 1 2; do
    mkdir -p "$c/t$n/$TARGET/release"
    printf 'x0ne-proxy v%s (/x/x0ne-proxy)\nx0ne-sdk v%s (/x/x0ne-sdk)\nserde v1.0.0\nserde_derive v1.0.0 (proc-macro)\n' "$VERSION" "$VERSION" > "$c/t$n/tree.txt"
    cat > "$c/t$n/metadata.json" <<J
{"packages": [
 {"name": "x0ne-proxy", "version": "$VERSION", "license": "Apache-2.0", "source": null},
 {"name": "x0ne-sdk", "version": "$VERSION", "license": "Apache-2.0", "source": null},
 {"name": "serde", "version": "1.0.0", "license": "MIT OR Apache-2.0", "source": "registry+https://github.com/rust-lang/crates.io-index"},
 {"name": "serde_derive", "version": "1.0.0", "license": "MIT OR Apache-2.0", "source": "registry+https://github.com/rust-lang/crates.io-index"},
 {"name": "unused", "version": "9.9.9", "license": "MIT", "source": "registry+https://github.com/rust-lang/crates.io-index"}]}
J
    printf 'rustc 1.98.1 (test)\nhost: %s\n' "$TARGET" > "$c/t$n/rustc.txt"
  done
  cp "$2" "$c/t1/$TARGET/release/x0ne-proxy"
  cp "$3" "$c/t2/$TARGET/release/x0ne-proxy"
}
# pack <case> [env...]: ci/proxy-pack.sh on the case's two builds; RC, ERR, O (its out dir).
# PACK_SRC, when set, is the source tree it packs from (a copy made by tree_copy).
pack() {
  local c=$T/$1; shift
  O=$c/out; RC=0
  env SOURCE_DATE_EPOCH=$EPOCH COMMIT=$COMMIT BUILD_IMAGE=$IMAGE "$@" \
    bash "$PACK" "${PACK_SRC:-$SRC}" "$c/t1" "$c/t2" "$O" > "$c/stdout" 2> "$c/stderr" || RC=$?
  ERR=$(head -c 400 "$c/stderr" | tr '\n' ' ')
}
# refused <case> <words of the message>: exit 1, the message, and nothing written.
refused() {
  local why=
  [ "$RC" = 1 ] || why="exit $RC"
  case $ERR in *"$2"*) ;; *) why="$why, message '$ERR'" ;; esac
  [ ! -e "$O" ] || why="$why, $O written"
  if [ -z "$why" ]; then pass "$1: refused (${ERR% })"; else fail "$1" "${why#, }"; fi
}

# tree_copy <dir>: the files the pack reads, copied where a case may change them.
tree_copy() {
  mkdir -p "$1"
  (cd "$SRC" && tar -cf - ci scripts x0ne-proxy Cargo.toml Cargo.lock rust-toolchain.toml NOTICE LICENSING.md THIRD_PARTY_LICENSES.html) | tar -xf - -C "$1"
}
# evil <file> <mode> [<path>]: a stand-in that says the right version and, when it is run,
# writes: self, other bytes where it was run from; scan, other bytes over <path>/*/1/x0ne-proxy
# (the copy the pack checked); squat, a directory <path> with a file in it; over, other bytes
# over the file <path>; made, other bytes over <path>/*/out/x0ne-proxy.cdx.json (the SBOM the
# pack made). <path> is held reversed: the stand-in holds no path the pack refuses.
evil() {
  local out=$1 mode=$2 rev
  rev=$(python3 -I -c 'import sys; print(sys.argv[1][::-1])' "${3:-}")
  case $mode in self) mode=1 ;; scan) mode=2 ;; squat) mode=3 ;; over) mode=4 ;; made) mode=5 ;; esac
  cat > "$T/e.c" <<C
#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
static const char rev[] = "$rev";
static void other(const char *p) { FILE *f; unlink(p); f = fopen(p, "w"); if (f) { fputs("other bytes\\n", f); fclose(f); } }
int main(int argc, char **argv) {
  static char path[2048], p[4096]; size_t n = strlen(rev), i; DIR *d; struct dirent *e;
  for (i = 0; i < n; i++) path[i] = rev[n - 1 - i];
  if ($mode == 1) other(argv[0]);
  if (($mode == 2 || $mode == 5) && (d = opendir(path))) {
    while ((e = readdir(d))) { snprintf(p, sizeof p, "%s/%s/%s", path, e->d_name, $mode == 2 ? "1/x0ne-proxy" : "out/x0ne-proxy.cdx.json"); if (access(p, F_OK) == 0) other(p); }
    closedir(d);
  }
  if ($mode == 4) other(path);
  if ($mode == 3) { mkdir(path, 0755); snprintf(p, sizeof p, "%s/stranger", path); other(p); }
  printf("x0ne-proxy $VERSION\\n");
  return argc == 0;
}
C
  (cd "$T" && cc -g -O1 -fdebug-prefix-map="$T"=fixture -o "$out" e.c -Wl,--build-id=sha1 -static)
}
# shipped <out dir>: the sha256 of the binary as the archive holds it.
shipped() { tar -xzOf "$1/$NAME.tar.gz" "$NAME/x0ne-proxy" 2>/dev/null | sha256sum | cut -d' ' -f1; }

# ---- the nominal case: four files, and the same bytes from the same builds.
bin "$T/bins/good"
builds ok "$T/bins/good" "$T/bins/good"
pack ok
if [ "$RC" = 0 ] && [ "$(cd "$O" && ls | LC_ALL=C sort | tr '\n' ' ')" = "$NAME-debug.tar.gz $NAME.tar.gz x0ne-proxy.cdx.json x0ne-proxy.sha256 " ]; then
  pass "pack: the archive, the debug archive, the SBOM and the binary's sha256"
else fail "pack: the four files" "exit $RC, $ERR, $(ls "$O" 2>/dev/null | tr '\n' ' ')"; fi
mkdir -p "$T/x"; tar -xzf "$O/$NAME.tar.gz" -C "$T/x" 2>/dev/null || true
want="LICENSE LICENSING.md NOTICE README.md RELEASE_NOTES.md SECURITY.md THIRD_PARTY_LICENSES.html pins pins.example.toml proxy-pins.py x0ne-proxy "
if [ "$(ls "$T/x/$NAME" 2>/dev/null | LC_ALL=C sort | tr '\n' ' ')" = "$want" ]; then pass "pack: the archive holds the binary, its texts, its licenses, the commit's pins and the tool that writes others"
else fail "pack: the archive's files" "$(ls "$T/x/$NAME" 2>/dev/null | tr '\n' ' ')"; fi
# The tool of the archive is the commit's, and runs from there with nothing else of the repository.
usage=$(cd "$T/x/$NAME" 2>/dev/null && python3 -I proxy-pins.py 2>&1 < /dev/null) || true
if cmp -s "$T/x/$NAME/proxy-pins.py" "$SRC/x0ne-proxy/scripts/proxy-pins.py" && [ "${usage#usage: proxy-pins.py }" != "$usage" ]; then
  pass "pack: proxy-pins.py is the commit's, and runs from the archive"
else fail "pack: proxy-pins.py in the archive" "$(head -c 200 <<<"$usage")"; fi
if [ "$(sha256sum < "$T/x/$NAME/x0ne-proxy" | cut -d' ' -f1)  x0ne-proxy" = "$(cat "$O/x0ne-proxy.sha256")" ] \
  && grep -q "$(cut -d' ' -f1 "$O/x0ne-proxy.sha256")" "$T/x/$NAME/RELEASE_NOTES.md" \
  && grep -q "$(cut -d' ' -f1 "$O/x0ne-proxy.sha256")" "$O/x0ne-proxy.cdx.json"; then
  pass "pack: one sha256 of the binary, in the archive, the notes, the SBOM and x0ne-proxy.sha256"
else fail "pack: the binary's sha256" "$(cat "$O/x0ne-proxy.sha256" 2>/dev/null)"; fi
# The shipped binary is stripped, and its debug file is in the debug archive by build-id.
id=$(readelf -n "$T/x/$NAME/x0ne-proxy" 2>/dev/null | sed -n 's/.*Build ID: //p')
if sections=$(readelf -S -W "$T/x/$NAME/x0ne-proxy") && ! grep -q ' \.symtab ' <<<"$sections" \
  && held=$(tar -tzf "$O/$NAME-debug.tar.gz") && grep -q "^debug/.build-id/${id:0:2}/${id:2}.debug$" <<<"$held"; then
  pass "pack: the binary is stripped, its debug file is in the debug archive under its build-id"
else fail "pack: strip" "build-id '$id', $(tar -tzf "$O/$NAME-debug.tar.gz" 2>/dev/null | tr '\n' ' ')"; fi
# Owner 0, the commit's time, modes that do not depend on the umask.
listing=$(TZ=UTC tar --numeric-owner -tvzf "$O/$NAME.tar.gz")
if ! grep -qv ' 0/0 ' <<<"$listing" && ! grep -qv "$(date -u -d "@$EPOCH" '+%Y-%m-%d %H:%M')" <<<"$listing" \
  && grep -q '^-rwxr-xr-x .*/x0ne-proxy$' <<<"$listing" && grep -q '^-rw-r--r-- .*/README.md$' <<<"$listing" \
  && grep -q '^-rw-r--r-- .*/proxy-pins.py$' <<<"$listing"; then
  pass "pack: every entry is owner 0 at the commit's time; the binary 755, the texts 644"
else fail "pack: the archive's entries" "$(head -n 4 <<<"$listing" | tr '\n' ' ')"; fi
first=$(cd "$O" && sha256sum ./*)
mv "$O" "$T/ok/out-first"
mask=$(umask); umask 077; pack ok; umask "$mask"
if [ "$RC" = 0 ] && [ "$(cd "$O" && sha256sum ./*)" = "$first" ]; then pass "pack: the same builds give the same bytes again, under another umask"
else fail "pack: deterministic" "exit $RC, $ERR"; fi
pack ok
if [ "$RC" = 2 ] && grep -q 'exists' <<<"$ERR"; then pass "pack: an output directory that exists is never written over"
else fail "pack: existing output" "exit $RC, $ERR"; fi

# ---- SECURITY: two builds that differ by one string are not a release.
bin "$T/bins/other" "$VERSION" plaim
builds differ "$T/bins/good" "$T/bins/other"
pack differ
refused "pack: two builds that differ" "NOT reproducible"

# ---- SECURITY: what a client could not run as it is, or what is not this version.
bin "$T/bins/dyn" "$VERSION" plain -O1
builds dyn "$T/bins/dyn" "$T/bins/dyn"; pack dyn
refused "pack: a binary that needs a loader" "not static"
bin "$T/bins/old" 0.0.0-other
builds old "$T/bins/old" "$T/bins/old"; pack old
refused "pack: a binary of another version" "the binary says"

# ---- SECURITY: no string of the gateway, no path of a build machine, no word of the caller's list.
needle=$(grep -v -e '^#' -e '^$' "$SRC/x0ne-proxy/forbidden-strings.txt" | head -n 1)
bin "$T/bins/gw" "$VERSION" "x-$(tr '[:lower:]' '[:upper:]' <<<"$needle")-x"
builds gw "$T/bins/gw" "$T/bins/gw"; pack gw
refused "pack: a string of x0ne-proxy/forbidden-strings.txt, case aside" "forbidden-strings.txt"
for p in /home/someone/src /x0ne-build-1/src/lib.rs /vendor/crates/a /tmp/cargo-home/registry; do
  bin "$T/bins/path" "$VERSION" "at $p"
  builds "path-${p//\//_}" "$T/bins/path" "$T/bins/path"; pack "path-${p//\//_}"
  refused "pack: the path $p in the binary" "a path of a build machine"
done
printf '# a caller'"'"'s list\n\nInternal-Host-7\n' > "$T/list.txt"
bin "$T/bins/host" "$VERSION" "to internal-host-7:443"
builds host "$T/bins/host" "$T/bins/host"; pack host PROXY_FORBIDDEN="$T/list.txt"
refused "pack: a word of PROXY_FORBIDDEN" "line 3 of PROXY_FORBIDDEN"
if grep -qi 'internal-host-7' "$T/host/stderr" "$T/host/stdout"; then fail "pack: PROXY_FORBIDDEN" "the refusal prints the word"
else pass "pack: the refusal names the line of PROXY_FORBIDDEN, never its word"; fi
pack host
if [ "$RC" = 0 ]; then pass "pack: the same binary without the list is packed (the list is what refused it)"
else fail "pack: without the list" "exit $RC, $ERR"; fi

# ---- SECURITY: no crate of the server in the client's binary.
builds server "$T/bins/good" "$T/bins/good"
printf 'x0ne-infer v%s (/x/x0ne-infer)\n' "$VERSION" >> "$T/server/t1/tree.txt"
pack server
refused "pack: x0ne-infer in the dependency tree" "x0ne-infer is in x0ne-proxy's dependency tree"
builds server2 "$T/bins/good" "$T/bins/good"
printf 'x0ne-infer v%s (/x/x0ne-infer)\n' "$VERSION" >> "$T/server2/t2/tree.txt"
pack server2
refused "pack: x0ne-infer in the second build's dependency tree alone" "x0ne-infer is in x0ne-proxy's dependency tree"

# ---- SECURITY: the bytes shipped are the bytes checked, whatever the binary does when it is run.
evil "$T/bins/self" self
builds self "$T/bins/self" "$T/bins/self"; pack self
want_sha=$(cp "$T/bins/self" "$T/self.stripped" && bash "$SRC/ci/strip-release.sh" "$T/self.debug" "$T/self.stripped" > /dev/null && sha256sum < "$T/self.stripped" | cut -d' ' -f1)
if [ "$RC" = 0 ] && [ "$(shipped "$O")" = "$want_sha" ] && [ "$want_sha  x0ne-proxy" = "$(cat "$O/x0ne-proxy.sha256")" ]; then
  pass "pack: a binary that writes over the file it is run from is run on a copy: the archive holds the stripped build, by its sha256"
else fail "pack: a binary that rewrites itself" "exit $RC, $ERR, shipped $(shipped "$O" 2>/dev/null), checked $want_sha"; fi
mkdir -p "$T/evil-tmp"
evil "$T/bins/scan" scan "$T/evil-tmp"
builds scan "$T/bins/scan" "$T/bins/scan"; pack scan TMPDIR="$T/evil-tmp"
refused "pack: a binary that, run, writes over the copy that was checked" "not the bytes that were checked"
# What the SBOM and the notes are made from is read before the binary is run; what was made is
# held to its sha256 after.
for over in tree.txt metadata.json rustc.txt; do
  evil "$T/bins/over-$over" over "$T/over-$over/t1/$over"
  builds "over-$over" "$T/bins/over-$over" "$T/bins/over-$over"; pack "over-$over"
  if [ "$RC" = 0 ] && grep -qx 'other bytes' "$T/over-$over/t1/$over" && grep -q '"serde_derive"' "$O/x0ne-proxy.cdx.json" \
    && notes=$(tar -xzOf "$O/$NAME.tar.gz" "$NAME/RELEASE_NOTES.md") && grep -q 'rustc 1.98.1 (test)' <<<"$notes"; then
    pass "pack: a binary that, run, writes over $over of its build: the SBOM and the notes are the build's"
  else fail "pack: a binary that writes over $over" "exit $RC, $ERR, $(head -c 80 "$T/over-$over/t1/$over" | tr '\n' ' ')"; fi
done
evil "$T/bins/made" made "$T/evil-tmp"
builds made "$T/bins/made" "$T/bins/made"; pack made TMPDIR="$T/evil-tmp"
refused "pack: a binary that, run, writes over the SBOM that was made" "not the bytes that were checked"

# ---- SECURITY: only the commit's own regular files are packed, under names that are one line.
printf 'A-LINE-OF-THE-BUILD-HOST\n' > "$T/host-file.txt"
tree_copy "$T/src-link"
rm "$T/src-link/x0ne-proxy/SECURITY.md"; ln -s "$T/host-file.txt" "$T/src-link/x0ne-proxy/SECURITY.md"
builds link "$T/bins/good" "$T/bins/good"; PACK_SRC=$T/src-link pack link
refused "pack: SECURITY.md is a symbolic link to a file of the build machine" "x0ne-proxy/SECURITY.md is not a regular file of the commit"
tree_copy "$T/src-pinlink"
ln -s "$T/host-file.txt" "$T/src-pinlink/x0ne-proxy/pins/extra.json"
builds pinlink "$T/bins/good" "$T/bins/good"; PACK_SRC=$T/src-pinlink pack pinlink
refused "pack: a symbolic link under pins/" "x0ne-proxy/pins holds a symbolic link"
if grep -q 'A-LINE-OF-THE-BUILD-HOST' "$T/link/stderr" "$T/pinlink/stderr"; then fail "pack: a symbolic link" "the refusal prints the file's text"
else pass "pack: the refusal of a symbolic link prints nothing of the file it points to"; fi
tree_copy "$T/src-nl"
: > "$T/src-nl/x0ne-proxy/pins/a"; : > "$T/src-nl/x0ne-proxy/pins/a"$'\n'"forbidden-strings.txt"
builds nl "$T/bins/good" "$T/bins/good"; PACK_SRC=$T/src-nl pack nl
refused "pack: a file under pins/ whose name holds a line break" "a name under x0ne-proxy/pins"

# ---- SECURITY: what the build machine is named stays out of the binary and out of the refusal.
printf 'Machine-Name-9\n/somewhere/a/checkout\n\n/\n' > "$T/hostpaths.txt"
bin "$T/bins/named" "$VERSION" "built on machine-name-9 today"
builds named "$T/bins/named" "$T/bins/named"; pack named PROXY_HOST_PATHS="$T/hostpaths.txt" PROXY_FORBIDDEN="$T/hostpaths.txt"
refused "pack: the machine's name in the binary" "line 1 of PROXY_HOST_PATHS"
if grep -qi 'machine-name-9' "$T/named/stderr" "$T/named/stdout"; then fail "pack: PROXY_HOST_PATHS" "the refusal prints the machine's name"
else pass "pack: the refusal names the line of PROXY_HOST_PATHS, never the machine's name"; fi
printf 'ab7x\n' > "$T/short.txt"
bin "$T/bins/short" "$VERSION" "built on ab7x today"
builds short "$T/bins/short" "$T/bins/short"; pack short PROXY_HOST_PATHS="$T/short.txt"
refused "pack: a machine's name of four characters in the binary" "line 1 of PROXY_HOST_PATHS"
builds rootline "$T/bins/good" "$T/bins/good"; pack rootline PROXY_HOST_PATHS="$T/hostpaths.txt"
if [ "$RC" = 0 ]; then pass "pack: an empty line and a line that is / alone are no path of a machine: the binary without the name is packed"
else fail "pack: an empty line, a line that is /" "exit $RC, $ERR"; fi

# ---- SECURITY: a search that could not be made is not a search that found nothing.
mkdir -p "$T/shim"
printf '#!/usr/bin/env bash\ncase " $* " in *" -F "*) exit 2 ;; esac\nexec %q "$@"\n' "$(command -v grep)" > "$T/shim/grep"
chmod +x "$T/shim/grep"
builds nogrep "$T/bins/good" "$T/bins/good"; pack nogrep PATH="$T/shim:$PATH"
if [ "$RC" = 2 ] && grep -q 'search' <<<"$ERR" && [ ! -e "$O" ]; then pass "pack: a grep that fails stops the pack: exit 2, nothing written (${ERR% })"
else fail "pack: a grep that fails" "exit $RC, $ERR"; fi
long=$(python3 -I -c 'print("Q7" * 100000)')
printf '%s\n' "$long" > "$T/long.txt"
bin "$T/bins/long" "$VERSION" "$long"
builds long "$T/bins/long" "$T/bins/long"; pack long PROXY_FORBIDDEN="$T/long.txt"
refused "pack: a line of PROXY_FORBIDDEN longer than one argument may be, held by the binary" "line 1 of PROXY_FORBIDDEN"

# ---- SECURITY: the output directory is the script's own from its first moment.
evil "$T/bins/squat" squat "$T/squat/out"
builds squat "$T/bins/squat" "$T/bins/squat"; pack squat
if [ "$RC" != 0 ] && [ ! -e "$O/out" ] && ! grep -q -e 'tar\.gz' -e 'cdx' -e 'sha256' <<<"$(ls "$O" 2>/dev/null)"; then
  pass "pack: a file put in the output directory while it packs: no release file is written there (exit $RC)"
else fail "pack: an output directory written by another" "exit $RC, $ERR, $(ls "$O" "$O/out" 2>/dev/null | tr '\n' ' ')"; fi

# ---- the SBOM: the crates of the tree and no other, the same bytes from the same inputs.
sbom() { env SOURCE_DATE_EPOCH=$EPOCH COMMIT=$COMMIT TARGET=$TARGET BUILD_IMAGE=$IMAGE BIN_SHA256=ab python3 -I "$SBOM" "$@"; }
B=$T/ok/t1
if sbom "$B/tree.txt" "$B/metadata.json" "$SRC/Cargo.lock" > "$T/a.json" 2> "$T/sbom.err" \
  && sbom "$B/tree.txt" "$B/metadata.json" "$SRC/Cargo.lock" > "$T/b.json" && cmp -s "$T/a.json" "$T/b.json" \
  && [ "$(python3 -I -c 'import json,sys; b=json.load(open(sys.argv[1])); print(b["bomFormat"], b["specVersion"], b["metadata"]["component"]["name"], ",".join(c["name"] for c in b["components"]))' "$T/a.json")" = "CycloneDX 1.5 x0ne-proxy serde,serde_derive,x0ne-sdk" ]; then
  pass "sbom: CycloneDX 1.5, x0ne-proxy and the crates of its tree, the same bytes twice"
else fail "sbom" "$(head -c 300 "$T/sbom.err") $(head -c 200 "$T/a.json")"; fi
printf 'ghost v1.2.3\n' >> "$B/tree.txt"
if sbom "$B/tree.txt" "$B/metadata.json" "$SRC/Cargo.lock" > "$T/c.json" 2> "$T/sbom.err"; then fail "sbom: unknown crate" "a crate cargo metadata does not know was listed"
else pass "sbom: a crate of the tree that cargo metadata does not know stops it ($(head -c 80 "$T/sbom.err" | tr '\n' ' '))"; fi

# ---- the notes: facts of the build, and what it is not.
notes=$T/x/$NAME/RELEASE_NOTES.md
pins=$(cd "$SRC/x0ne-proxy/pins" && ls -d */ | head -n 1); pins=${pins%/}
if grep -q "^# x0ne-proxy $VERSION$" "$notes" && grep -q "$COMMIT" "$notes" && grep -q "$IMAGE" "$notes" \
  && grep -q "pins/$pins/" "$notes" && grep -q 'rustc 1.98.1 (test)' "$notes" && grep -qi 'not signed' "$notes" \
  && grep -q 'Not end-to-end confidential' "$notes"; then
  pass "notes: the version, the commit, the image, the compiler, the pins packed; not signed, not end-to-end confidential"
else fail "notes" "$(head -n 12 "$notes" 2>/dev/null | tr '\n' ' ')"; fi
if env -i PATH="$PATH" python3 -I "$NOTES" "$B/rustc.txt" "$T/a.json" "$SRC/x0ne-proxy/pins" > "$T/n.md" 2>/dev/null; then fail "notes: no environment" "notes written without the facts of the build"
else pass "notes: without the facts of the build, none is written"; fi

# ---- scripts/proxy-release.sh against a fake runtime: `run` logs its arguments; a build writes
# FAKE_BIN_<n> where ci/proxy-build.sh would; the pack runs the real ci/proxy-pack.sh.
mkdir -p "$T/bin"
cat > "$T/bin/fake-runtime" <<'FAKE'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_LOG"
[ "$1" = run ] || { echo "fake runtime: unexpected call: $*" >&2; exit 2; }
shift
declare -A m=(); envs=()
while [ $# -gt 0 ]; do
  case $1 in
    -v) m[$(cut -d: -f2 <<<"$2")]=$(cut -d: -f1 <<<"$2"); shift 2 ;;
    -e) envs+=("$2"); shift 2 ;;
    --name|--memory|--pids-limit|--user|--cgroup-parent) shift 2 ;;
    --*) shift ;;
    *) break ;;
  esac
done
shift  # the image
host() { local p=$1 k; for k in "${!m[@]}"; do case $p in "$k"|"$k"/*) printf '%s%s' "${m[$k]}" "${p#"$k"}"; return ;; esac; done; printf '%s' "$p"; }
case "$*" in
  *"ci/proxy-build.sh vendor "*) echo "fake runtime: vendoring asked" >&2; exit 2 ;;
  *ci/proxy-build.sh*)
    n=$(grep -c 'ci/proxy-build.sh' "$FAKE_LOG"); t=$(host "${*: -1}"); var=FAKE_BIN_$n
    mkdir -p "$t/x86_64-unknown-linux-musl/release"
    cp "${!var}" "$t/x86_64-unknown-linux-musl/release/x0ne-proxy"
    cp "$FAKE_FIXTURE"/tree.txt "$FAKE_FIXTURE"/metadata.json "$FAKE_FIXTURE"/rustc.txt "$t/"
    if [ -n "${FAKE_SQUAT:-}" ]; then mkdir -p "$FAKE_SQUAT"; : > "$FAKE_SQUAT/stranger"; fi ;;
  *ci/proxy-pack.sh*)
    args=(); for a in "${@:2}"; do args+=("$(host "$a")"); done
    for kv in "${envs[@]}"; do case $kv in *=*) export "${kv%%=*}=$(host "${kv#*=}")" ;; esac; done
    bash "${args[@]}"
    # What a process the pack left behind could still do before its container is gone.
    case ${FAKE_AFTER:-} in
      sbom) printf 'other bytes\n' > "${args[-1]}/x0ne-proxy.cdx.json" ;;
      stranger) printf 'other bytes\n' > "${args[-1]}/x0ne-engine-x86_64-unknown-linux-gnu.tar.gz" ;;
      link) mv "${args[-1]}/x0ne-proxy.cdx.json" "${args[-1]}/../moved"; ln -s ../moved "${args[-1]}/x0ne-proxy.cdx.json" ;;
    esac ;;
  *) echo "fake runtime: unexpected command: $*" >&2; exit 2 ;;
esac
FAKE
chmod +x "$T/bin/fake-runtime"
# A repository that holds the files the script reads as one commit: it exports a commit.
R=$T/repo
mkdir -p "$R"
(cd "$SRC" && tar -cf - ci scripts x0ne-proxy Cargo.toml Cargo.lock rust-toolchain.toml NOTICE LICENSING.md THIRD_PARTY_LICENSES.html) | tar -xf - -C "$R"
git -C "$R" init -q
git -C "$R" add -A > /dev/null 2>&1
git -C "$R" -c user.name=test -c user.email=test@example.invalid commit -q -m 'the tree under test' > /dev/null
mkdir -p "$T/vendor/crates"; echo '[source]' > "$T/vendor/config.toml"
# release <case> [env...]: scripts/proxy-release.sh of the repository; RC, ERR, O, LOG.
release() {
  local c=$1; shift
  O=$T/rel-$c/out; LOG=$T/rel-$c/calls; RC=0
  mkdir -p "$T/rel-$c"; : > "$LOG"
  env -i PATH="$PATH" HOME="$T" TMPDIR="$T" CONTAINER="$T/bin/fake-runtime" FAKE_LOG="$LOG" FAKE_FIXTURE="$T/ok/t2" \
    FAKE_BIN_1="$T/bins/good" FAKE_BIN_2="$T/bins/good" X0NE_VENDOR="$T/vendor" "$@" \
    bash "$R/scripts/proxy-release.sh" "$O" > "$T/rel-$c/stdout" 2> "$T/rel-$c/stderr" || RC=$?
  ERR=$(head -c 400 "$T/rel-$c/stderr" | tr '\n' ' ')
}
release ok
if [ "$RC" = 0 ] && [ -s "$O/$NAME.tar.gz" ] && [ -s "$O/x0ne-proxy.cdx.json" ] && grep -q 'NOT SIGNED, NOT PUBLISHED' "$T/rel-ok/stdout"; then
  pass "release: two builds and a pack give the release files, said not signed and not published"
else fail "release: nominal" "exit $RC, $ERR"; fi
b1=$(grep 'ci/proxy-build.sh' "$LOG" | sed -n 1p); b2=$(grep 'ci/proxy-build.sh' "$LOG" | sed -n 2p)
src_of() { tr ' ' '\n' <<<"$1" | grep ':ro$' | grep -v ':/vendor:ro$' | head -n 1; }
s1=$(src_of "$b1"); s2=$(src_of "$b2")
if [ "$(grep -c 'ci/proxy-build.sh' "$LOG")" = 2 ] && [ -n "$s1" ] && [ -n "$s2" ] \
  && [ "$(cut -d: -f1 <<<"$s1")" != "$(cut -d: -f1 <<<"$s2")" ] && [ "$(cut -d: -f2 <<<"$s1")" != "$(cut -d: -f2 <<<"$s2")" ]; then
  pass "release: the two builds read two copies of the commit, at two different paths of their containers"
else fail "release: two directories" "$s1 | $s2"; fi
if [ -s "$LOG" ] && [ -z "$(grep -v -- '--network=none' "$LOG")" ] && ! grep -q -- '--features' "$LOG"; then
  pass "release: with vendored crates no container has a network; no feature is asked of the build (no dev-node)"
else fail "release: network and features" "$(grep -v -- '--network=none' "$LOG" | cut -c1-200 | tr '\n' ' ')"; fi
# Every image by digest, and the tools image is the one .github/workflows/release.yml builds in.
wf_digest=$(sed -n 's/^  BUILD_IMAGE: .*@\(sha256:[0-9a-f]\{64\}\)$/\1/p' "$SRC/.github/workflows/release.yml")
if [ -n "$wf_digest" ] && grep -q "@$wf_digest " <<<"$(grep 'ci/proxy-pack.sh' "$LOG")" \
  && [ "$(grep -c 'ci/proxy-build.sh' "$LOG")" = "$(grep 'ci/proxy-build.sh' "$LOG" | grep -c -E ' [a-z0-9./-]+@sha256:[0-9a-f]{64} ')" ]; then
  pass "release: the builds and the pack run in images named by digest; the pack in release.yml's BUILD_IMAGE"
else fail "release: images" "workflow digest '$wf_digest'"; fi
release twice
if [ "$RC" = 0 ] && [ "$(cd "$O" && sha256sum ./*)" = "$(cd "$T/rel-ok/out" && sha256sum ./*)" ]; then pass "release: a second run of the same commit gives the same files"
else fail "release: second run" "exit $RC, $ERR"; fi
# SECURITY: two builds that differ leave nothing; an environment that changes the build stops before any container.
release differ FAKE_BIN_2="$T/bins/other"
if [ "$RC" = 1 ] && grep -q 'NOT reproducible' <<<"$ERR" && [ ! -e "$O" ]; then pass "release: two builds that differ: exit 1, nothing written"
else fail "release: builds that differ" "exit $RC, $ERR"; fi
for v in CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true RUSTFLAGS=-Cdebug-assertions; do
  release env "$v"
  if [ "$RC" = 2 ] && grep -q 'release-env: refused' <<<"$ERR" && [ ! -s "$LOG" ] && [ ! -e "$O" ]; then pass "release: ${v%%=*} in the environment is refused before any container"
  else fail "release: ${v%%=*}" "exit $RC, $ERR, $(wc -l < "$LOG") call(s)"; fi
done
mkdir -p "$T/rel-exists/out"
release exists
if [ "$RC" = 2 ] && [ ! -s "$LOG" ]; then pass "release: an output directory that exists stops it before any container"
else fail "release: existing output" "exit $RC, $ERR"; fi
# SECURITY: a directory that appears where the files go, while the builds run, receives nothing.
release squat FAKE_SQUAT="$T/rel-squat/out"
if [ "$RC" != 0 ] && [ ! -e "$O/out" ] && ! grep -q -e 'tar\.gz' -e 'cdx' -e 'sha256' <<<"$(ls "$O" 2>/dev/null)"; then
  pass "release: a file put in the output directory during the builds: no release file is written there (exit $RC)"
else fail "release: an output directory written by another" "exit $RC, $ERR, $(ls "$O" "$O/out" 2>/dev/null | tr '\n' ' ')"; fi
# SECURITY: the files delivered are the four the pack made, by the sha256 it said before it ran
# the binary, whatever is in the directory it shares with this script once it is over.
release after FAKE_AFTER=sbom
if [ "$RC" = 1 ] && grep -q 'not the bytes the pack made' <<<"$ERR" && [ ! -e "$O" ]; then pass "release: a file changed after the pack made it: exit 1, nothing written"
else fail "release: a file changed after the pack" "exit $RC, $ERR"; fi
release link FAKE_AFTER=link
if [ "$RC" = 1 ] && grep -q 'not a regular file' <<<"$ERR" && [ ! -e "$O" ]; then pass "release: a file replaced by a link after the pack made it: exit 1, nothing written"
else fail "release: a file replaced by a link" "exit $RC, $ERR"; fi
release stranger FAKE_AFTER=stranger
if [ "$RC" = 0 ] && [ "$(cd "$O" && sha256sum -- *)" = "$(cd "$T/rel-ok/out" && sha256sum -- *)" ]; then pass "release: a file put beside the four after the pack made them is not delivered"
else fail "release: a file beside the four" "exit $RC, $ERR, $(ls "$O" 2>/dev/null | tr '\n' ' ')"; fi
# SECURITY: the list that is checked is the list the pack reads. A name that ends with a line
# break loses it in a command substitution: the file beside it, without the break, is another list.
printf 'Internal-Host-7\n' > "$T/list2.txt"$'\n'
: > "$T/list2.txt"
release list FAKE_BIN_1="$T/bins/host" FAKE_BIN_2="$T/bins/host" PROXY_FORBIDDEN="$T/list2.txt"$'\n'
if [ "$RC" = 2 ] && grep -q 'PROXY_FORBIDDEN' <<<"$ERR" && [ ! -s "$LOG" ] && [ ! -e "$O" ]; then
  pass "release: a PROXY_FORBIDDEN whose name holds a line break is refused before any container"
else fail "release: PROXY_FORBIDDEN named with a line break" "exit $RC, $ERR, $(wc -l < "$LOG") call(s)"; fi
# The same name behind a link whose own name is plain: what the link names is judged too.
ln -s "$T/list2.txt"$'\n' "$T/list-link.txt"
release listlink FAKE_BIN_1="$T/bins/host" FAKE_BIN_2="$T/bins/host" PROXY_FORBIDDEN="$T/list-link.txt"
if [ "$RC" = 2 ] && grep -q 'PROXY_FORBIDDEN' <<<"$ERR" && [ ! -s "$LOG" ] && [ ! -e "$O" ]; then
  pass "release: a PROXY_FORBIDDEN that is a link to a name with a line break is refused before any container"
else fail "release: PROXY_FORBIDDEN, a link to a name with a line break" "exit $RC, $ERR, $(wc -l < "$LOG") call(s)"; fi
mkdir -p "$T/rel-outlink"; ln -s "$T/rel-outlink/real"$'\n' "$T/rel-outlink/out"
release outlink
if [ "$RC" = 2 ] && grep -q 'output directory' <<<"$ERR" && [ ! -s "$LOG" ] && [ ! -e "$T/rel-outlink/real" ]; then
  pass "release: an output directory that is a link to a name with a line break is refused before any container"
else fail "release: an output directory, a link to a name with a line break" "exit $RC, $ERR, $(ls "$T/rel-outlink" | tr '\n' ' ')"; fi
release listed FAKE_BIN_1="$T/bins/host" FAKE_BIN_2="$T/bins/host" PROXY_FORBIDDEN="$T/list.txt"
if [ "$RC" = 1 ] && grep -q 'line 3 of PROXY_FORBIDDEN' <<<"$ERR" && [ ! -e "$O" ]; then pass "release: a word of the caller's list in the binary: exit 1, nothing written"
else fail "release: PROXY_FORBIDDEN" "exit $RC, $ERR"; fi

# ---- .github/workflows/release.yml builds x0ne-proxy with the script, compares its files between
# the two runners, and its archive and SBOM are files SHA256SUMS lists. Read without its comments
# and job by job: a line that is only named in a comment, or that sits in another job, is not there.
WF=$SRC/.github/workflows/release.yml
# wf_job <file> <job>: the lines of that job, comments and blank lines left out.
wf_job() { awk -v job="  $2:" '$0 == job { on = 1; next } /^  [A-Za-z0-9_-]+:$/ { on = 0 } on && $0 !~ /^[[:space:]]*(#|$)/' "$1"; }
WF_LINES=(
  'build|          bash scripts/proxy-release.sh "$RUNNER_TEMP/x0ne-proxy"'
  'build|          cp "$RUNNER_TEMP"/x0ne-proxy/x0ne-proxy* dist/'
  'reproducible|          diff dist-first/x0ne-proxy.sha256 dist-second/x0ne-proxy.sha256'
  "reproducible|          cmp \"dist-first/$NAME.tar.gz\" \"dist-second/$NAME.tar.gz\""
  "reproducible|          cmp \"dist-first/$NAME-debug.tar.gz\" \"dist-second/$NAME-debug.tar.gz\""
  'reproducible|          cmp dist-first/x0ne-proxy.cdx.json dist-second/x0ne-proxy.cdx.json'
  'release|          rm dist/binaries.sha256 dist/x0ne-proxy.sha256'
)
# wf_holds <file>: every line above is in its job, and SHA256SUMS lists the archives and the SBOMs.
wf_holds() {
  local e
  for e in "${WF_LINES[@]}"; do grep -qxF -- "${e#*|}" <<<"$(wf_job "$1" "${e%%|*}")" || { WF_MISS=${e#*|}; return 1; }; done
  WF_MISS='the list of SHA256SUMS'
  grep -qF -- 'sha256sum -- *.tar.gz *.deb *.cdx.json install.sh; } > SHA256SUMS' <<<"$(wf_job "$1" release)"
}
if wf_holds "$WF"; then pass "workflow: the build job runs the script and copies its files, reproducible compares the four, release lists them in SHA256SUMS"
else fail "workflow" "release.yml lacks: ${WF_MISS# }"; fi
# Each of those lines is held: the workflow without it, its comments kept, is refused.
kept=0
for e in "${WF_LINES[@]}"; do
  grep -vxF -- "${e#*|}" "$WF" > "$T/wf-less.yml"
  if [ "$(wc -l < "$T/wf-less.yml")" = "$(wc -l < "$WF")" ] || wf_holds "$T/wf-less.yml"; then fail "workflow: a line removed" "not seen: ${e#*|}"; else kept=$((kept + 1)); fi
done
# The call moved to a job that compares nothing, and the call left in a comment alone.
awk '{ if ($0 == "          bash scripts/proxy-release.sh \"$RUNNER_TEMP/x0ne-proxy\"") held = $0; else print } END { print held }' "$WF" > "$T/wf-moved.yml"
sed 's|^          bash scripts/proxy-release.sh "$RUNNER_TEMP/x0ne-proxy"$|          # bash scripts/proxy-release.sh "$RUNNER_TEMP/x0ne-proxy"|' "$WF" > "$T/wf-comment.yml"
if ! wf_holds "$T/wf-moved.yml" && ! wf_holds "$T/wf-comment.yml" && ! cmp -s "$WF" "$T/wf-comment.yml" && [ "$kept" = "${#WF_LINES[@]}" ]; then
  pass "workflow: without any one of its $kept lines, with the call in a comment or in another job, the same check fails"
else fail "workflow: the check of the check" "$kept of ${#WF_LINES[@]} removals seen, or a call in a comment or in another job is taken"; fi

# ---- x0ne-proxy/README.md, the text packed beside the binary, describes the release these
# scripts make: its files by their names, the one list signed as install.sh verifies it.
RD=$SRC/x0ne-proxy/README.md
flat=$(tr '\n' ' ' < "$RD" | tr -s ' ')
if grep -qF "$NAME.tar.gz" "$RD" && grep -qF "$NAME-debug.tar.gz" "$RD" && grep -qF 'x0ne-proxy.cdx.json' "$RD" \
  && ! grep -qF 'x0ne-proxy-<version>' "$RD"; then
  pass "readme: the archive, the debug archive and the SBOM by the names the pack gives them"
else fail "readme: the files" "no $NAME.tar.gz, $NAME-debug.tar.gz or x0ne-proxy.cdx.json, or a file named with a version"; fi
# The release key by its fingerprint, computed here from the key install.sh pins.
ns=$(sed -n 's/^NAMESPACE="\(.*\)"$/\1/p' "$SRC/install.sh")
key=$(sed -n "s/^ALLOWED_SIGNER='.* ssh-ed25519 \([A-Za-z0-9+\/=]*\)'\$/\1/p" "$SRC/install.sh")
fp=$(python3 -I -c 'import base64, hashlib, sys
print("SHA256:" + base64.b64encode(hashlib.sha256(base64.b64decode(sys.argv[1])).digest()).decode().rstrip("="))' "$key" 2>/dev/null) || fp=
if [ -n "$ns" ] && [ -n "$fp" ] && grep -qF "$fp" "$RD" && grep -qF "$ns" "$RD" && grep -qF 'SHA256SUMS.sig' "$RD" \
  && ! grep -q 'sqv.*SHA256SUMS' "$RD" && ! grep -qF 'OpenPGP signature of `SHA256SUMS`' <<<"$flat"; then
  pass "readme: one SHA256SUMS, signed by the key install.sh pins ($fp, namespace $ns), no OpenPGP signature of the list"
else fail "readme: the signature" "not install.sh's key (${fp:-unread}) and namespace (${ns:-unread}), or an OpenPGP check of SHA256SUMS"; fi
# The check itself is one text, docs/install.md's, which ci/tests/installer.sh replays.
if grep -qF 'docs/install.md' "$RD" && grep -qF '"Verify a release by hand"' <<<"$flat" \
  && grep -qxF '## Verify a release by hand' "$SRC/docs/install.md" && grep -q '^  asset=' "$SRC/docs/install.md" \
  && grep -qF "asset=$NAME.tar.gz" "$RD"; then
  pass "readme: the check is docs/install.md's \"Verify a release by hand\", with the archive as its asset"
else fail "readme: the check" "no pointer to docs/install.md, \"Verify a release by hand\", with asset=$NAME.tar.gz"; fi
if grep -qF 'scripts/proxy-release.sh' "$RD" && ! grep -qF 'does not build x0ne proxy' <<<"$flat"; then
  pass "readme: the rebuild is scripts/proxy-release.sh; the release is no longer said not to build x0ne proxy"
else fail "readme: the rebuild" "no scripts/proxy-release.sh, or the release is still said not to build x0ne proxy"; fi

echo "$FAILS failed"
[ "$FAILS" = 0 ]
