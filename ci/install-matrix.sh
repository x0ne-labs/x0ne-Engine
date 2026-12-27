#!/usr/bin/env bash
# shellcheck disable=SC2016 # the scripts in single quotes run inside the containers
# install.sh in disposable containers (make install-check): ci/tests/installer.sh as an
# ordinary user, without network, in Debian 13, Ubuntu 24.04 LTS, Fedora 43, and Alpine 3,
# where the release binaries cannot start (no glibc loader) and only the refusal is tested.
# The Debian container also runs it as root, for the cases that need chown (a directory or a
# program of another account), and shellcheck on the installer and its tests.
#
#   ci/install-matrix.sh [debian13|ubuntu2404|fedora43|alpine3 ...]     default: all four
#
# ENGINE_ARCHIVE=<x0ne-engine-x86_64-unknown-linux-gnu.tar.gz>: the good release serves that
# archive, so the real binaries are installed and run; with it,
# PROXY_ARCHIVE=<x0ne-proxy-x86_64-unknown-linux-musl.tar.gz>, the real x0ne-proxy of that
# release, which install.sh puts beside them: ENGINE_ARCHIVE without it fails here, in one
# line, before any container (PROXY_ARCHIVE alone: the real x0ne-proxy beside the fake
# x0ne of the tests, which runs it). ENGINE_DEB=<.deb>: also dpkg -i it as
# root in Debian and Ubuntu, run its four binaries (each an ELF program; x0ne --version names
# x0ne, x0ne-engine's line and the three programs not installed, x0ne-proxy last: the package
# does not ship it; x0ne list is x0ne-engine list,
# output and exit status), dpkg -r it. CONTAINER: podman (default)
# or docker (GitHub Actions). CI_CGROUP_PARENT: with podman, the cgroup of every container.
# The client images (ci/Containerfile.install) are built once per base, with network.
set -euo pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd)
RUN=${CONTAINER:-podman}
# Index digests (multi-architecture), read on 2026-11-07.
declare -A BASE=(
  [debian13]=docker.io/library/debian@sha256:918311b7b6c4c6f68b232ba516584925f6c78ad82b6fd534b98979df6438e483
  [ubuntu2404]=docker.io/library/ubuntu@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55
  [fedora43]=docker.io/library/fedora@sha256:f01112b9a1f1d0504ad962d9adfa401425033f8ab067e0a821904ebdde5b8ca5
  [alpine3]=docker.io/library/alpine@sha256:294b683cb724975bec92580e1e685676bd4b50bda910ddb8c51d4cabeaec77e6
)
ORDER=(debian13 ubuntu2404 fedora43 alpine3)
distros=("$@")
[ ${#distros[@]} -gt 0 ] || distros=("${ORDER[@]}")
for d in "${distros[@]}"; do
  [ -n "${BASE[$d]:-}" ] || { echo "install-matrix: unknown distribution $d (known: ${ORDER[*]})" >&2; exit 2; }
done

opts=(--rm --network=none)
if [ "$RUN" = podman ] && [ -n "${CI_CGROUP_PARENT:-}" ]; then opts+=(--cgroup-parent="$CI_CGROUP_PARENT"); fi
mounts=(-v "$SRC:/src:ro")
# The cases that need bash under en_US.UTF-8 fail without them, never skip (Alpine has
# neither, and stops before them: no glibc loader).
envs=(-e X0NE_REQUIRE_CI_TOOLS=1)
if [ -n "${ENGINE_ARCHIVE:-}" ] && [ -z "${PROXY_ARCHIVE:-}" ]; then
  echo "install-matrix: ENGINE_ARCHIVE is given without PROXY_ARCHIVE: the real x0ne wants the real x0ne-proxy of its release beside it (x0ne-proxy-x86_64-unknown-linux-musl.tar.gz)" >&2; exit 2
fi
if [ -n "${ENGINE_ARCHIVE:-}" ]; then
  mounts+=(-v "$(realpath "$ENGINE_ARCHIVE"):/release/archive.tar.gz:ro")
  envs+=(-e ENGINE_ARCHIVE=/release/archive.tar.gz)
fi
if [ -n "${PROXY_ARCHIVE:-}" ]; then
  mounts+=(-v "$(realpath "$PROXY_ARCHIVE"):/release/proxy.tar.gz:ro")
  envs+=(-e PROXY_ARCHIVE=/release/proxy.tar.gz)
fi
if [ -n "${ENGINE_DEB:-}" ]; then
  mounts+=(-v "$(realpath "$ENGINE_DEB"):/release/x0ne-engine.deb:ro")
fi

fails=0
# step <label> <command...>: prints the output indented, then one verdict line.
step() {
  local label=$1 out rc=0
  shift
  out=$("$@" 2>&1) || rc=$?
  printf '%s\n' "$out" | sed 's/^/  /'
  if [ "$rc" = 0 ]; then echo "PASS  $label"; else echo "FAIL  $label (exit $rc)"; fails=$((fails + 1)); fi
}

for d in "${distros[@]}"; do
  base=${BASE[$d]}
  key=$({ cat "$SRC/ci/Containerfile.install"; echo "$base"; } | sha256sum | cut -c1-12)
  img=localhost/x0ne-engine-install-$d:$key
  if ! "$RUN" image inspect "$img" >/dev/null 2>&1; then
    echo "install-matrix: building $img"
    "$RUN" build -q --build-arg BASE="$base" -t "$img" -f "$SRC/ci/Containerfile.install" "$SRC/ci" >/dev/null
  fi
  name=x0ne-engine-install-$d-$$
  step "$d: install.sh" "$RUN" run "${opts[@]}" --name "$name" "${mounts[@]}" "${envs[@]}" "$img" \
    sh /src/ci/tests/installer.sh
  if [ "$d" = debian13 ]; then
    step "$d: install.sh as root" "$RUN" run "${opts[@]}" --name "$name-root" --user 0 "${mounts[@]}" "${envs[@]}" "$img" \
      sh /src/ci/tests/installer.sh
    step "$d: shellcheck" "$RUN" run "${opts[@]}" --name "$name-shellcheck" "${mounts[@]}" "$img" sh -euc '
      shellcheck --version | sed -n 2p
      shellcheck --shell=sh /src/install.sh /src/ci/tests/installer.sh
      shellcheck /src/ci/install-matrix.sh /src/ci/deb-pack.sh /src/ci/tests/deb-pack.sh
      echo "shellcheck: clean"'
  fi
  if [ -n "${ENGINE_DEB:-}" ] && { [ "$d" = debian13 ] || [ "$d" = ubuntu2404 ]; }; then
    step "$d: dpkg -i the .deb" "$RUN" run "${opts[@]}" --name "$name-deb" --user 0 "${mounts[@]}" "$img" sh -euc '
      dpkg -i /release/x0ne-engine.deb >/tmp/dpkg.log 2>&1 || { cat /tmp/dpkg.log; exit 3; }
      dpkg -s x0ne-engine | grep -E "^(Status|Version):"
      for b in x0ne x0ne-engine x0ne-engine-cloud x0ne-engine-proxy; do
        [ "$(od -An -tx1 -N4 "/usr/bin/$b" | tr -d " \n")" = 7f454c46 ] || { echo "/usr/bin/$b is not an ELF program"; exit 5; }
        "/usr/bin/$b" --version
      done
      cat /usr/share/x0ne-engine/x0ne-engine.version
      # x0ne --version: x0ne at the version of x0ne-engine, its line, then the three programs not
      # installed: the package does not ship x0ne-proxy, which install.sh puts beside x0ne.
      e=$(x0ne-engine --version | head -n 1)
      v=$(x0ne --version)
      want=$(printf "x0ne %s\n%s\nx0ne-run: not installed\nx0ne-code: not installed\nx0ne-proxy: not installed" "${e#x0ne-engine }" "$e")
      [ "$v" = "$want" ] || { printf "x0ne --version printed:\n%s\nnot:\n%s\n" "$v" "$want"; exit 5; }
      echo "x0ne --version: the 5 lines expected"
      rc1=0; l1=$(x0ne list 2>&1) || rc1=$?
      rc2=0; l2=$(x0ne-engine list 2>&1) || rc2=$?
      if [ "$l1" != "$l2" ] || [ "$rc1" != "$rc2" ]; then
        printf "x0ne list (exit %s):\n%s\nx0ne-engine list (exit %s):\n%s\n" "$rc1" "$l1" "$rc2" "$l2"; exit 5
      fi
      echo "x0ne list: what x0ne-engine list prints, exit $rc1"
      dpkg -r x0ne-engine >/dev/null
      for b in x0ne x0ne-engine; do
        if [ -e "/usr/bin/$b" ]; then echo "dpkg -r left /usr/bin/$b"; exit 4; fi
      done
      echo "installed, ran, removed"'
  fi
done
[ "$fails" = 0 ] || { echo "install-matrix: $fails failed"; exit 1; }
echo "install-matrix: all passed (${distros[*]})"
