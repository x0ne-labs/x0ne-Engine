#!/usr/bin/env bash
# The release files of x0ne-proxy from one commit: two clean builds of the commit's files, in
# two different directories (ci/proxy-build.sh, static, x86_64-unknown-linux-musl), held to the
# same bytes and packed by ci/proxy-pack.sh. Signs, tags, pushes and publishes nothing.
#
#   scripts/proxy-release.sh <out dir> [<commit>, default HEAD]
#
# <out dir> must not exist: the script makes it when it starts, removes it if it writes nothing,
# and delivers into it by one rename, only if nothing else was put in it since. It receives
# x0ne-proxy-x86_64-unknown-linux-musl.tar.gz, its
# -debug.tar.gz, x0ne-proxy.cdx.json and x0ne-proxy.sha256; .github/workflows/release.yml runs
# this script on two runners, compares these files and lists them in the release's SHA256SUMS.
# Exit 0 written, 1 refused (builds that differ, or a check of ci/proxy-pack.sh), 2 not run.
#
# Environment: CONTAINER (podman; docker in the workflow). X0NE_VENDOR, a directory that
# `cargo vendor --locked --versioned-dirs` wrote for this Cargo.lock, with its config.toml
# (make ci keeps one): no container then has a network and no image is pulled. Without it the
# crates are vendored first, in the one container that has a network. X0NE_WORK, where the build
# trees go (default: a new directory, removed after). X0NE_CGROUP_PARENT, the cgroup of the
# containers. X0NE_LOCK, a file each container is run under (flock). PROXY_FORBIDDEN, a list
# the caller keeps: one byte string per line that the binary and its debug file must not hold
# (a name with a control character or ':', its own or the one a link leads to, is refused: the
# file checked is the file mounted).
# ci/release-env.sh refuses CARGO_PROFILE_* and RUSTFLAGS in the environment first.
set -euo pipefail
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
die() { printf 'proxy-release: %s\n' "$*" >&2; exit 2; }
[ $# -ge 1 ] && [ $# -le 2 ] || die "usage: scripts/proxy-release.sh <out dir> [<commit>]"
# A command substitution drops a final line break: such a name would be another directory.
case $1 in *[[:cntrl:]]*) die "the output directory's name holds a control character" ;; esac
# real <realpath's arguments...>: REAL, the path whole, with the line break its last name may end in.
real() {
  REAL=$(realpath "$@" && printf x) || return
  REAL=${REAL%$'\n'x}
}
real -m -- "$1" || die "no path for the output directory"
OUT=$REAL
case $OUT in *[[:cntrl:]]*) die "the output directory is a link to a name that holds a control character" ;; esac
[ ! -e "$OUT" ] || die "$OUT exists; move it away first"
COMMIT=$(git -C "$ROOT" rev-parse --verify "${2:-HEAD}^{commit}") || die "no such commit: ${2:-HEAD}"
bash "$ROOT/ci/release-env.sh"
C=${CONTAINER:-podman}
# rust:1.98.1-alpine, by index digest: the compiler, musl and gcc that make the binary.
PROXY_BUILD_IMAGE=docker.io/library/rust@sha256:7cc1c22d77d9432f7fe012a70e6d3e555af54c2a6832700ed7d553f1769ae89f
# rust:1.98.1-bookworm, the BUILD_IMAGE of .github/workflows/release.yml (ci/tests/proxy-release.sh
# holds the two to one digest): the strip, the checks and the pack; glibc, no musl.
TOOLS_IMAGE=docker.io/library/rust@sha256:93ce27a88655056a51dbdd8f5f2d7ddc071c7b0070fb288a37b5a285fc83971e
EPOCH=$(git -C "$ROOT" show -s --format=%ct "$COMMIT")
# The caller's list: the file checked here is the file the pack reads. Its name is not printed.
FORBIDDEN=()
if [ -n "${PROXY_FORBIDDEN:-}" ]; then
  case $PROXY_FORBIDDEN in *[[:cntrl:]]* | *:*) die "PROXY_FORBIDDEN: a control character or ':' in the file's name" ;; esac
  [ -f "$PROXY_FORBIDDEN" ] || die "PROXY_FORBIDDEN names no regular file"
  real -e -- "$PROXY_FORBIDDEN" || die "PROXY_FORBIDDEN: no path for the file it names"
  LIST=$REAL
  case $LIST in *[[:cntrl:]]* | *:*) die "PROXY_FORBIDDEN: a control character or ':' in the path of the file it names" ;; esac
  FORBIDDEN=(-v "$LIST":/forbidden.txt:ro -e PROXY_FORBIDDEN=/forbidden.txt)
fi
VENDOR=${X0NE_VENDOR:-}
PULL=never
[ -n "$VENDOR" ] || PULL=missing
case $(basename "$C") in
  docker) AS=(--user "$(id -u):$(id -g)") ;;
  *) AS=(--userns=keep-id) ;;
esac
WORK= KEEP=1 STAGE= RESERVED=0
# The build trees are large and rebuilt from the commit: kept only where the caller named the
# place. The output directory is removed if it is still empty: a run that wrote nothing left nothing.
cleanup() {
  [ "$KEEP" = 1 ] || rm -rf "$WORK"
  [ -z "$STAGE" ] || rm -rf "$STAGE"
  [ "$RESERVED" = 0 ] || rmdir "$OUT" 2> /dev/null || true
}
trap cleanup EXIT
if [ -n "${X0NE_WORK:-}" ]; then WORK=$X0NE_WORK; mkdir -p "$WORK"; else WORK=$(mktemp -d); KEEP=0; fi
[ -z "$(ls -A "$WORK")" ] || die "$WORK is not empty"
# mkdir makes the directory or fails: from here the name is this run's, not a later comer's.
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT" || die "$OUT could not be made, or another made it first"
RESERVED=1
# run <name> <arguments of run...>: one container, removed after, under X0NE_LOCK when set.
run() {
  local name=$1
  shift
  ${X0NE_LOCK:+flock "$X0NE_LOCK"} "$C" run --rm --pull="$PULL" --name "x0ne-proxy-release-$$-$name" \
    ${X0NE_CGROUP_PARENT:+--cgroup-parent="$X0NE_CGROUP_PARENT"} "${AS[@]}" "$@"
}
echo "proxy-release: x0ne-proxy at $COMMIT (commit time $EPOCH), work in $WORK"
mkdir "$WORK/tree"
git -C "$ROOT" archive "$COMMIT" | tar -x -C "$WORK/tree"
if [ -z "$VENDOR" ]; then
  VENDOR=$WORK/vendor
  mkdir "$VENDOR"
  run vendor -v "$WORK/tree":/src:ro -v "$VENDOR":/vendor "$PROXY_BUILD_IMAGE" sh /src/ci/proxy-build.sh vendor /src
fi
[ -s "$VENDOR/config.toml" ] || die "$VENDOR/config.toml: no vendored crates"

# build <n> <dir in the container>: the commit's files and no other, an empty target, no network.
build() {
  local d=$WORK/build-$1
  mkdir -p "$d/target"
  cp -a "$WORK/tree" "$d/src"
  run "build-$1" --network=none --memory=8g --pids-limit=4096 -e SOURCE_DATE_EPOCH="$EPOCH" \
    -v "$d/src":"$2/src":ro -v "$VENDOR":/vendor:ro -v "$d/target":"$2/target" \
    "$PROXY_BUILD_IMAGE" sh "$2/src/ci/proxy-build.sh" "$2/src" "$2/target"
}
build 1 /x0ne-build-1
build 2 /x0ne-build-2/tree

# What this machine would leave in a binary: its name, this checkout, the work directory, HOME.
printf '%s\n' "$(uname -n)" "$ROOT" "$WORK" "${HOME:-}" > "$WORK/host-paths.txt"
# What the pack says is kept here, where no container writes: its `made` lines come before it
# runs the binary, so the first four are the pack's own whatever the binary says after them.
said=$(run pack --network=none --memory=4g -e SOURCE_DATE_EPOCH="$EPOCH" -e COMMIT="$COMMIT" -e BUILD_IMAGE="$PROXY_BUILD_IMAGE" \
  -e PROXY_HOST_PATHS=/work/host-paths.txt "${FORBIDDEN[@]}" -v "$WORK":/work "$TOOLS_IMAGE" \
  bash /work/tree/ci/proxy-pack.sh /work/tree /work/build-1/target /work/build-2/target /work/out)
printf '%s\n' "$said"
NAME=x0ne-proxy-x86_64-unknown-linux-musl
FILES=("$NAME-debug.tar.gz" "$NAME.tar.gz" x0ne-proxy.cdx.json x0ne-proxy.sha256)
made=$(sed -n 's/^proxy-pack: made //p' <<<"$said" | sed -n 1,4p)
refuse() { printf 'proxy-release: refused: %s; nothing is written\n' "$*" >&2; exit 1; }
# Beside the destination, on its file system: one rename delivers the files, and it fails if
# the directory made above is no longer empty.
STAGE=$(mktemp -d "$OUT.XXXXXX")
# The four files and no other, held to what the pack said of them: its container, and whatever
# the binary left running in it, is gone.
for f in "${FILES[@]}"; do
  [ -f "$WORK/out/$f" ] && [ ! -L "$WORK/out/$f" ] || refuse "$f, as the pack left it, is not a regular file"
  cp -- "$WORK/out/$f" "$STAGE/$f"
done
[ "$(cd "$STAGE" && sha256sum -- "${FILES[@]}")" = "$made" ] || refuse "the files are not the bytes the pack made"
chmod 644 "$STAGE"/*
chmod 755 "$STAGE"
mv -T "$STAGE" "$OUT" 2> /dev/null \
  || refuse "$OUT was written to by another while the files were made"
STAGE= RESERVED=0
echo "proxy-release: wrote $OUT"
(cd "$OUT" && sha256sum -- *)
echo "proxy-release: NOT SIGNED, NOT PUBLISHED"
