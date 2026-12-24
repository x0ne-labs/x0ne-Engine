#!/usr/bin/env bash
# The tests of x0ne-proxy, alone: as released, its doctests with them, then with dev-node.
# In a build of the whole workspace x0ne-infer turns on x0ne-sdk's TEST anchors, under which the
# release pins are refused (tests/release_pins.rs): both CIs leave x0ne-proxy out of their
# workspace tests (--exclude x0ne-proxy) and run this one script, ci/inside.sh in its steps
# test-proxy and test-timing-proxy, .github/workflows/ci.yml in its job test.
# Usage: ci/proxy-tests.sh [cargo test argument...] [--together|--alone]
#   --together  the tests at once, but those held on the host's clock (modules host_clock)
#   --alone     those, one at a time, by the same two commands: each ran once and passed
# Neither: one, then the other. Exit: cargo's own code, or 1 when a run's output is not whole or
# its tests on the host's clock are not those of ci/host-clock-tests-proxy.txt (with dev-node,
# those of ci/host-clock-tests-proxy-dev.txt too).
set -euo pipefail
cd "$(dirname "$0")/.."
half=
case ${*: -1} in --together | --alone) half=${*: -1}; set -- "${@:1:$#-1}" ;; esac
LISTED=ci/host-clock-tests-proxy.txt
# both <checker's mode> <libtest arguments...>: the two commands.
both() {
  local mode=$1; shift
  python3 -I ci/host-clock-ran.py "$mode" "$LISTED" \
    cargo test --locked -p x0ne-proxy "${ARGS[@]}" -- "$@"
  python3 -I ci/host-clock-ran.py "$mode" "$LISTED,ci/host-clock-tests-proxy-dev.txt" \
    cargo test --locked -p x0ne-proxy --all-targets --features dev-node "${ARGS[@]}" -- "$@"
}
ARGS=("$@")
[ "$half" = --alone ] || both absent --skip ::host_clock::
[ "$half" = --together ] || both ran ::host_clock:: --test-threads=1
