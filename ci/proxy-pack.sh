#!/usr/bin/env bash
# The release files of x0ne-proxy from two clean builds of one commit (ci/proxy-build.sh), or a
# refusal that writes nothing. Run by scripts/proxy-release.sh in the image
# .github/workflows/release.yml builds in (glibc, no musl; binutils, GNU tar, gzip, python3).
#   SOURCE_DATE_EPOCH=<commit time> COMMIT=<sha> BUILD_IMAGE=<the builds' image> \
#     ci/proxy-pack.sh <source dir> <target dir 1> <target dir 2> <out dir>
# Each binary is stripped as every delivered one (ci/strip-release.sh). Refused, exit 1: the two
# stripped binaries or their debug files differ; the binary needs a loader or a library; it does
# not say `x0ne-proxy <the workspace's version>` when a copy of it is run here, last, in a
# directory thrown away after; the binary or the debug file read back from the archives, or once
# it was run any of the four files, is not the bytes that were hashed before; a file it packs or runs is a symbolic link or is not the
# commit's own regular file, or a name under pins/ holds another character than letters, digits,
# '.', '_' and '-'; a crate of the server is in the dependency tree of either build; it holds a
# string of x0ne-proxy/forbidden-strings.txt; it or its debug file holds a path of a build
# machine (PATHS), a line of PROXY_HOST_PATHS (the machine's name and its own paths, whatever
# their length) or a line of PROXY_FORBIDDEN, a list the caller keeps: for those two the refusal
# names the line, never its text, and the text is never an argument of a command. A search
# that cannot be made (grep exit 2 or more) stops the pack, exit 2.
# Writes <out dir>: x0ne-proxy-<target>.tar.gz (the binary, its README, SECURITY.md, licenses,
# pins, proxy-pins.py and its release notes), x0ne-proxy-<target>-debug.tar.gz (the debug file, by build-id),
# x0ne-proxy.cdx.json (scripts/proxy-sbom.py) and x0ne-proxy.sha256. The same builds give the
# same bytes. <out dir> is made by this script when it starts (it must not exist, its parent
# must) and receives the four files by one rename, only if nothing else was put in it since.
# Before it runs the binary it says on stdout the sha256 of each of the four, a line
# `proxy-pack: made <sha256>  <name>`: its caller holds the files to them once nothing of this
# script is left (scripts/proxy-release.sh).
# Tested by ci/tests/proxy-release.sh.
set -euo pipefail
die() { printf 'proxy-pack: %s\n' "$*" >&2; exit 2; }
refuse() { printf 'proxy-pack: refused: %s; nothing is written\n' "$*" >&2; exit 1; }
[ $# = 4 ] || die "usage: SOURCE_DATE_EPOCH=<t> COMMIT=<sha> BUILD_IMAGE=<ref> ci/proxy-pack.sh <source dir> <target dir 1> <target dir 2> <out dir>"
src=$1 t1=$2 t2=$3 out=$4
: "${SOURCE_DATE_EPOCH:?the commit time}" "${COMMIT:?the commit}" "${BUILD_IMAGE:?the image of the builds}"
TARGET=x86_64-unknown-linux-musl
NAME=x0ne-proxy-$TARGET
# What a build directory, cargo's home or an unmapped source would leave (ci/proxy-build.sh).
PATHS=(/home/ /root/ /Users/ /srv/ /mnt/ x0ne-build- /vendor/crates /tmp/home /tmp/cargo-home)
[ ! -e "$out" ] || die "$out exists; move it away first"
version=$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$src/Cargo.toml" | head -n 1)
[ -n "$version" ] || die "no version in $src/Cargo.toml"
# own <path in the source>: a regular file of the commit, with no symbolic link on the way to it.
# What a link points to on the machine that packs is not the commit's, and is never read here.
root=$(realpath -e -- "$src")
own() {
  [ -f "$src/$1" ] && [ ! -L "$src/$1" ] && [ "$(realpath -e -- "$src/$1")" = "$root/$1" ] \
    || refuse "$1 is not a regular file of the commit (a symbolic link, or no file)"
}
PACKED=(x0ne-proxy/README.md x0ne-proxy/SECURITY.md x0ne-proxy/LICENSE x0ne-proxy/pins.example.toml x0ne-proxy/scripts/proxy-pins.py NOTICE LICENSING.md THIRD_PARTY_LICENSES.html)
for f in "${PACKED[@]}" Cargo.toml Cargo.lock x0ne-proxy/forbidden-strings.txt ci/strip-release.sh scripts/proxy-sbom.py scripts/proxy-release-notes.py; do own "$f"; done
[ -d "$src/x0ne-proxy/pins" ] && [ ! -L "$src/x0ne-proxy/pins" ] || refuse "x0ne-proxy/pins is not a directory of the commit"
[ -z "$(cd "$src/x0ne-proxy" && find pins ! -type f ! -type d -print -quit | head -c 1 | tr -c x x)" ] \
  || refuse "x0ne-proxy/pins holds a symbolic link, or what is neither a file nor a directory"
# One name, one line, one path, the same in every tar: the text printed holds no other character.
odd=$(cd "$src/x0ne-proxy" && LC_ALL=C find pins -name '*[!A-Za-z0-9._-]*' -print -quit | head -c 120 | LC_ALL=C tr -c 'A-Za-z0-9._/-' '?')
[ -z "$odd" ] || refuse "a name under x0ne-proxy/pins holds another character than letters, digits, '.', '_' and '-' ($odd)"
work=$(mktemp -d)
run= stage= reserved=0
# Whatever ends the script: no work left, and the output directory removed if it is still empty.
cleanup() {
  rm -rf "$work" ${run:+"$run"} ${stage:+"$stage"}
  [ "$reserved" = 0 ] || rmdir "$out" 2> /dev/null || true
}
trap cleanup EXIT
# mkdir makes the directory or fails: from here the name is this run's, not a later comer's.
mkdir "$out" || die "$out could not be made, or another made it first"
reserved=1

for n in 1 2; do
  t=t$n
  [ -f "${!t}/$TARGET/release/x0ne-proxy" ] || die "${!t}/$TARGET/release/x0ne-proxy: not built"
  mkdir -p "$work/$n"
  cp "${!t}/$TARGET/release/x0ne-proxy" "$work/$n/x0ne-proxy"
  bash "$src/ci/strip-release.sh" "$work/$n/debug" "$work/$n/x0ne-proxy" > "$work/$n/strip.txt"
done
bin=$work/1/x0ne-proxy
sha=$(sha256sum < "$bin" | cut -d' ' -f1)
cmp -s "$bin" "$work/2/x0ne-proxy" \
  || refuse "the two builds differ: NOT reproducible (sha256 $sha and $(sha256sum < "$work/2/x0ne-proxy" | cut -d' ' -f1))"
dbg=$(cd "$work/1/debug" && find . -type f | LC_ALL=C sort)
[ "$(printf '%s\n' "$dbg" | grep -c .)" = 1 ] || die "strip-release left $(printf '%s\n' "$dbg" | grep -c .) debug files"
cmp -s "$work/1/debug/$dbg" "$work/2/debug/$dbg" || refuse "the debug files of the two builds differ: NOT reproducible"
dsha=$(sha256sum < "$work/1/debug/$dbg" | cut -d' ' -f1)

# found <grep arguments>: 0 found, 1 not found. A grep that fails found nothing and proves nothing.
found() {
  local rc=0
  LC_ALL=C grep -q "$@" || rc=$?
  [ "$rc" -le 1 ] || die "a search could not be made (grep exit $rc): no check, no release"
  return "$rc"
}
# A client runs it where there is no musl and no Rust.
segments=$(readelf -l -W "$bin")
dynamic=$(readelf -d -W "$bin")
if found ' INTERP ' <<<"$segments" || found '(NEEDED)' <<<"$dynamic"; then
  refuse "the binary is not static: it asks for a loader or a library"
fi
# The client's end only (x0ne-proxy/tests/no_gateway_code.rs holds the test build to the same).
# Both builds: the two binaries can be the same bytes with a crate in one tree alone.
for crate in x0ne-infer x0ne-engine-cloud x0ne-cli; do
  for t in "$t1" "$t2"; do
    if found "^$crate " "$t/tree.txt"; then refuse "$crate is in x0ne-proxy's dependency tree"; fi
  done
done
# holds <file> <byte string>: the string is in the file, case aside. The string is read from
# standard input: whatever its length, and never in the arguments of a process.
holds() { found -a -i -F -f - -- "$1" <<<"$2"; }
while IFS= read -r needle || [ -n "$needle" ]; do
  case $needle in '' | '#'*) continue ;; esac
  if holds "$bin" "$needle"; then refuse "the binary holds '$needle' (x0ne-proxy/forbidden-strings.txt)"; fi
done < "$src/x0ne-proxy/forbidden-strings.txt"
# no_line_of <file> <list> <the list's name>: no line of the list is in the file. A comment, an
# empty line and "/" alone are no line. The refusal gives the line's number: its text is private.
no_line_of() {
  local line=0 needle
  while IFS= read -r needle || [ -n "$needle" ]; do
    line=$((line + 1))
    case $needle in '' | '#'* | /) continue ;; esac
    if holds "$1" "$needle"; then refuse "line $line of $3 is in $(basename "$1")"; fi
  done < "$2"
}
for list in "${PROXY_HOST_PATHS:-}" "${PROXY_FORBIDDEN:-}"; do
  [ -z "$list" ] || [ -f "$list" ] || die "PROXY_HOST_PATHS or PROXY_FORBIDDEN names no file"
done
for f in "$bin" "$work/1/debug/$dbg"; do
  for needle in "${PATHS[@]}"; do
    if holds "$f" "$needle"; then refuse "a path of a build machine, '$needle', is in $(basename "$f")"; fi
  done
  [ -z "${PROXY_HOST_PATHS:-}" ] || no_line_of "$f" "$PROXY_HOST_PATHS" PROXY_HOST_PATHS
  [ -z "${PROXY_FORBIDDEN:-}" ] || no_line_of "$f" "$PROXY_FORBIDDEN" PROXY_FORBIDDEN
done

# The files: the same bytes for the same builds, whatever the umask.
pack=$work/pack/$NAME
install -d -m 755 "$pack" "$work/out"
install -m 755 "$bin" "$pack/x0ne-proxy"
export COMMIT TARGET BUILD_IMAGE VERSION="$version" BIN_SHA256="$sha" NAME
python3 -I "$src/scripts/proxy-sbom.py" "$t1/tree.txt" "$t1/metadata.json" "$src/Cargo.lock" > "$work/out/x0ne-proxy.cdx.json"
python3 -I "$src/scripts/proxy-release-notes.py" "$t1/rustc.txt" "$work/out/x0ne-proxy.cdx.json" "$src/x0ne-proxy/pins" > "$pack/RELEASE_NOTES.md"
chmod 644 "$pack/RELEASE_NOTES.md" "$work/out/x0ne-proxy.cdx.json"
for f in "${PACKED[@]}"; do own "$f"; install -m 644 "$src/$f" "$pack/"; done
# The pins of the images published when the commit was made, as the commit has them.
while IFS= read -r -d '' f; do
  own "x0ne-proxy/$f"
  install -D -m 644 "$src/x0ne-proxy/$f" "$pack/$f"
done < <(cd "$src/x0ne-proxy" && find pins -type f -print0 | LC_ALL=C sort -z)
find "$pack" "$work/1/debug" -type d -exec chmod 755 {} +
find "$work/1/debug" -type f -exec chmod 644 {} +
archive() { # archive <dir> <entry> <file>: sorted, owner 0, the commit's time, no gzip time.
  tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner --format=ustar -C "$1" -cf - "$2" \
    | gzip -n -9 > "$3"
}
archive "$work/pack" "$NAME" "$work/out/$NAME.tar.gz"
archive "$work/1" debug "$work/out/$NAME-debug.tar.gz"
kinds=$({ tar -tvzf "$work/out/$NAME.tar.gz"; tar -tvzf "$work/out/$NAME-debug.tar.gz"; } | cut -c1 | LC_ALL=C sort -u | tr -d '\n')
[ "$kinds" = "-d" ] || refuse "an archive holds an entry that is neither a file nor a directory"
# What ships is what was checked: both files are read back from the archives.
[ "$(tar -xzOf "$work/out/$NAME.tar.gz" "$NAME/x0ne-proxy" | sha256sum | cut -d' ' -f1)" = "$sha" ] \
  || refuse "the binary in the archive is not the bytes that were checked"
[ "$(tar -xzOf "$work/out/$NAME-debug.tar.gz" "debug/${dbg#./}" | sha256sum | cut -d' ' -f1)" = "$dsha" ] \
  || refuse "the debug file in the archive is not the bytes that were checked"
printf '%s  x0ne-proxy\n' "$sha" > "$work/out/x0ne-proxy.sha256"
FILES=("$NAME-debug.tar.gz" "$NAME.tar.gz" x0ne-proxy.cdx.json x0ne-proxy.sha256)
made=$(cd "$work/out" && sha256sum -- "${FILES[@]}")
sed 's/^/proxy-pack: made /' <<<"$made"
# The rest is read whole before the binary is run: what it writes over this file changes nothing.
{
# Nothing of the build is run before this: every file above was read and written without it. As
# a copy, in a directory of its own and without the environment: what it writes where it is run
# from is thrown away with it.
run=$(mktemp -d)
cp "$bin" "$run/x0ne-proxy"
says=$(cd "$run" && env -i ./x0ne-proxy --version 2>&1 < /dev/null) || true
rm -rf "$run"; run=
[ "$says" = "x0ne-proxy $version" ] || refuse "the binary says '$(printf '%s' "$says" | head -c 80 | tr -c ' -~' '?')', not 'x0ne-proxy $version'"
[ "$(sha256sum < "$bin" | cut -d' ' -f1)" = "$sha" ] || refuse "once it was run, the binary is not the bytes that were checked"
# Beside the destination, on its file system: one rename delivers the four files, and it fails
# if the directory made above is no longer empty.
stage=$(mktemp -d "$out.XXXXXX")
for f in "${FILES[@]}"; do cp -P "$work/out/$f" "$stage/$f"; done
[ "$(cd "$stage" && sha256sum -- "${FILES[@]}")" = "$made" ] || refuse "once the binary was run, the files are not the bytes that were checked"
chmod 644 "$stage"/*
chmod 755 "$stage"
mv -T "$stage" "$out" 2> /dev/null || refuse "$out was written to by another while the files were made"
stage= reserved=0
printf 'proxy-pack: x0ne-proxy %s, sha256 %s, %s bytes, the same from two builds\n' "$version" "$sha" "$(stat -c %s "$bin")"
exit 0
}
