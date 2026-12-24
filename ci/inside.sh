#!/usr/bin/env bash
# Runs inside the CI container (ci/ci.sh), with no network. Mounts: /src (the
# commit, read-only), /vendor (crates), /advisory-db (RustSec, read-only),
# /target, /out (step logs and steps.tsv). Exit 0 = every step green.
#
# The steps run in six lanes at once (CI_LANES=0: one after the other):
#   light  fmt ci-sh features deny gitleaks        no cargo build
#   a      clippy test test-doc           default features, /target/debug
#   b      clippy-all doc test-all        every feature, /target/all/debug
#          test-proxy                     x0ne-proxy without, then with dev-node, /target/all/debug
#   c      build-cloud                    /target/release (the profile that ships)
#          comment-invariance             /target/release (the .deb binaries, built twice)
#          release-refusal                x0ne-infer, release profile, default features, run
#   d      test-release                   /target/test-release/release (the same profile)
#   e      core                           x0ne-core's own workspace, /target/core, no nvcc
# Then, alone, once every lane is done, one after the other:
#          test-timing test-timing-all test-timing-proxy test-timing-release
#                                         the tests held on the host's clock (each in a module
#                                         host_clock), one at a time: each the very command of
#                                         test, test-all, test-proxy or test-release, which skip
#                                         them, for them alone (step, timed). Each of the eight
#                                         reads its own output (checked, or ci/proxy-tests.sh):
#                                         ci/host-clock-ran.py fails a step of ALONE unless every
#                                         test of its inventory (ci/host-clock-tests*.txt) ran
#                                         there once and passed, and a step that skips them if
#                                         one of them ran there
# No two lanes write one profile directory: a test that runs the real binary
# (CARGO_BIN_EXE_*) would otherwise run the one another lane just built with other
# features (lab_option.rs went red that way). The build of one lane overlaps the tests
# of the others; CPU is shared, so a step's seconds move while the wall clock drops.
# test-release has its own target directory in both modes: x0ne-sdk is a cdylib, which Cargo
# writes without a hash in its file name, so its build with the tests' `test-anchor` and its
# build without replaced each other in /target/release, and each replacement rebuilt x0ne-infer:
# 56 to 78 s of test-release and 20 s of build-cloud on every run, 17 runs of 17, with no
# source changed (2026-11-10).
#
# A tree may add a workspace with steps of its own (LICENSING.md): its ci/steps.sh, sourced
# here, sets EXTRA_STEPS (added to the default list) and EXTRA_LANE_B, EXTRA_LANE_C and
# EXTRA_LANE_E (the lanes they run in), and defines extra_step <name>, which runs one of them
# with `step` and returns 1 for a name it does not know.
# At most one such file; a tree without one runs the steps above.
#
# CI_PLAN=<tree> runs nothing: it prints the run of that tree (its ci/steps.sh sourced as /src's
# would be), one tab-separated line each: the step lists (`list <name> <steps>`: STEPS, ALONE and
# every LANE_*), each step as the run starts it (`step <name> <argument>...`), and `waited` once
# every lane is done. x0ne-infer's timing_partition reads it: the tests on the host's clock run
# alone, after every lane, in the build of each step that skips them.
set -uo pipefail
ALL_FEATURES=${CI_ALL_FEATURES:-x0ne-infer/nvml,x0ne-infer/probe}
PLAN=${CI_PLAN:-} TIMED=
EXTRA_STEPS= EXTRA_LANE_B= EXTRA_LANE_C= EXTRA_LANE_E=
extra_step() { return 1; }
extra=0
for f in "${PLAN:-/src}"/*/ci/steps.sh; do
  [ -f "$f" ] || continue
  extra=$((extra + 1))
  [ "$extra" = 1 ] || { echo "inside.sh: more than one ci/steps.sh under /src" >&2; exit 2; }
  # shellcheck source=/dev/null
  . "$f" || { echo "inside.sh: $f failed" >&2; exit 2; }
done
STEPS=${CI_STEPS:-fmt ci-sh features clippy clippy-all test test-doc test-all test-proxy test-release build-cloud comment-invariance release-refusal core doc deny gitleaks test-timing test-timing-all test-timing-proxy test-timing-release $EXTRA_STEPS}
LANES=${CI_LANES:-1}
LANE_LIGHT="fmt ci-sh features deny gitleaks"
LANE_A="clippy test test-doc"
LANE_B="clippy-all doc test-all test-proxy $EXTRA_LANE_B"
LANE_C="build-cloud comment-invariance release-refusal $EXTRA_LANE_C"
LANE_D="test-release"
LANE_E="core $EXTRA_LANE_E"
# The steps run alone, after the lanes: the tests on the host's clock, which a host whose CPUs
# the other lanes take can fail with nothing wrong in the code (2026-12-20). Each runs the command
# of the step it is named after (test-timing-all: test-all), its --skip ::host_clock:: swapped for
# ::host_clock:: --test-threads=1 (timed, step): the tests that step skips, in its build, one at a
# time. No lane runs one of them, whatever lane names it (lane).
ALONE="test-timing test-timing-all test-timing-proxy test-timing-release"
# The target directory of test-release (see the lanes above).
TEST_RELEASE_TARGET=/target/test-release
# The steps test, test-all and test-release run each test binary through ci/test-runner.sh:
# libtest prints the time of each test in the step's log.
TEST_RUNNER=CARGO_TARGET_$(rustc -vV | sed -n 's/^host: //p' | tr 'a-z.-' 'A-Z__')_RUNNER="bash /src/ci/test-runner.sh"

if [ -n "$PLAN" ]; then
  # plan <field...>: one line of the plan.
  plan() { local IFS=$'\t'; printf '%s\n' "$*"; }
  plan list STEPS "$STEPS"
  plan list ALONE "$ALONE"
  for v in "${!LANE_@}"; do plan list "$v" "${!v}"; done
else
  export HOME=/tmp/home CARGO_HOME=/tmp/cargo-home CARGO_TARGET_DIR=/target
  export XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share XDG_CACHE_HOME=$HOME/.cache
  # ci.sh runs this as an ordinary user (keep-id): tests/process_hardening.rs may not skip here.
  export X0NE_REQUIRE_NON_ROOT=1
  # The image ships jq: ci/tests/release-verify-tag.sh may not skip here either.
  export X0NE_REQUIRE_JQ=1
  # It ships cc, binutils, perl and dpkg-deb: ci/tests/strip-release.sh and deb-verify.sh may not skip.
  export X0NE_REQUIRE_CI_TOOLS=1
  mkdir -p "$HOME" "$CARGO_HOME" /out /out/steps.d
  # Vendored crates replace crates.io; the config is the one `cargo vendor` printed.
  cp /vendor/config.toml "$CARGO_HOME/config.toml"
  # The read-only mount is copied: cargo-deny takes a write lock on the database even offline.
  cp -r /advisory-db "$CARGO_HOME/advisory-dbs"
  if [ -x /usr/local/bin/sccache ] && [ -d /sccache ]; then
    export RUSTC_WRAPPER=/usr/local/bin/sccache SCCACHE_DIR=/sccache SCCACHE_CACHE_SIZE=${SCCACHE_CACHE_SIZE:-21474836480}
    sccache --start-server >/dev/null 2>&1 || true
  fi
  cd /src

  : > /out/steps.tsv
  rm -f /out/steps.d/*
fi
# step <name> <command...>: one log, one line in /out/steps.d/<name> (name, ok|fail, seconds,
# exit), one report printed in one write (lanes interleave otherwise). Under timed (TIMED: a step of
# ALONE), the command of the step it is named after, for the tests that step skips: its last two
# words, --skip ::host_clock::, become ::host_clock:: --test-threads=1 (of ci/proxy-tests.sh its last,
# --together, --alone), under the name of the step of ALONE; a command that does not end in them is
# refused. Under CI_PLAN, the line of the plan.
step() {
  local name=$1; shift
  if [ -n "$TIMED" ]; then
    if [ "$#" -ge 2 ] && [ "${*: -2}" = "--skip ::host_clock::" ]; then
      set -- "${@:1:$#-2}" ::host_clock:: --test-threads=1
    elif [ "${*: -1}" = --together ]; then
      set -- "${@:1:$#-1}" --alone
    else
      set -- untimed "$name" "$@"
    fi
    name=$TIMED
  fi
  if [ -n "$PLAN" ]; then plan step "$name" "$@"; return; fi
  local t0=$SECONDS report
  if "$@" > "/out/$name.log" 2>&1; then
    printf '%s\tok\t%d\t0\n' "$name" $((SECONDS - t0)) > "/out/steps.d/$name"
    report="ok    $name ($((SECONDS - t0)) s)"
  else
    local e=$?
    printf '%s\tfail\t%d\t%d\n' "$name" $((SECONDS - t0)) "$e" > "/out/steps.d/$name"
    report="FAIL  $name ($((SECONDS - t0)) s, exit $e)"$'\n'"$(tail -n 40 "/out/$name.log" | sed 's/^/      /')"
  fi
  printf '%s\n' "$report"
}

run_step() {
  case $1 in
    # Not --all: x0ne-core/ is another workspace. Its two copied crates are formatted in x0ne
    # Core (PROVENANCE.md); the one written here, x0ne-core/oracle, by step core.
    fmt)        step fmt cargo fmt -- --check ;;
    ci-sh)      step ci-sh bash -c "bash /src/ci/tests/ci-sh.sh && bash /src/ci/tests/release-verify-tag.sh && bash /src/ci/tests/coverage.sh" ;;
    # The clippy of the GitHub `clippy` job: -D warnings, then its PEDANTIC list (clippy_ci).
    features)   step features bash -c "python3 -I /src/ci/features.py --check && bash /src/ci/tests/features.sh" ;;
    clippy)     step clippy clippy_ci ;;
    clippy-all) step clippy-all clippy_ci --features "$ALL_FEATURES" ;;
    test)       step test checked env "$TEST_RUNNER" cargo test --locked --offline --workspace --exclude x0ne-proxy --all-targets -- --skip ::host_clock:: ;;
    # Not in the default list: every case of x0ne-engine-cloud/tests/chaos.rs (CI_STEPS=chaos).
    chaos)      step chaos env X0NE_ENGINE_CLOUD_CHAOS=full cargo test --locked --offline -p x0ne-engine-cloud --test chaos -- --nocapture ;;
    test-doc)   step test-doc cargo test --locked --offline --workspace --doc ;;
    # Its own target directory in both modes, the one of lane b: test-timing-all runs in its build.
    test-all)   step test-all checked env CARGO_TARGET_DIR=/target/all "$TEST_RUNNER" cargo test --locked --offline -p x0ne-infer --all-targets --features "$ALL_FEATURES" -- --skip ::host_clock:: ;;
    # x0ne-proxy alone, out of `test`: there x0ne-infer turns on x0ne-sdk's TEST anchors, and the
    # release pins fail (2026-12-18). Its tests without dev-node, its lint and tests with it. Its
    # script reads its own output through the checker, against its own inventories.
    test-proxy) step test-proxy proxy_dev env CARGO_TARGET_DIR=/target/all "$TEST_RUNNER" bash /src/ci/proxy-tests.sh --offline --together ;;
    # Tests gated on not(debug_assertions), of x0ne-infer and of x0ne-sdk, and the cloud_probe of
    # e2e-cloud.sh, in the profile that ships (release: Cargo.toml, line tables kept for
    # ci/strip-release.sh), in their own target directory: the builds of lane c have other
    # features of x0ne-sdk.
    test-release) step test-release checked env CARGO_TARGET_DIR="$TEST_RELEASE_TARGET" "$TEST_RUNNER" cargo test --locked --offline --release -p x0ne-infer -p x0ne-sdk --all-targets --features probe -- --skip ::host_clock:: ;;
    # The tests the four steps above skip, alone (ALONE): each step's own command, for them.
    test-timing | test-timing-all | test-timing-proxy | test-timing-release) timed "$1" ;;
    # The client build of docs/cloud.md, in /target/release, which no other step writes:
    # x0ne-engine-proxy without the TEST key, as a user builds it.
    build-cloud) step build-cloud bash -c 'cargo build --locked --release -p x0ne-infer --bin x0ne-engine --bin x0ne-engine-proxy -p x0ne-engine-cloud --bin x0ne-engine-cloud -p x0ne-cli --bin x0ne --offline && "$CARGO_TARGET_DIR"/release/x0ne-engine cloud --help >/dev/null' ;;
    # The four binaries of the .deb, built as make deb builds them, then again after a comment
    # appended at the end of four files: the same sha256 each (ci/comment-invariance.sh).
    comment-invariance) step comment-invariance bash /src/ci/comment-invariance.sh ;;
    # x0ne-infer built with the release profile, run with no argument, refuses as a release build.
    release-refusal) step release-refusal release_refusal ;;
    # x0ne-core's workspace without a GPU or nvcc (ci/core-cpu.sh): the CPU reference of the
    # kernels, the tests of the copied runtime that need no device, the same under
    # AddressSanitizer; the GPU tests are compiled. make core-gpu runs them on a GPU.
    core)       step core env CARGO_TARGET_DIR=/target/core bash /src/ci/core-cpu.sh ;;
    doc)        step doc env RUSTDOCFLAGS="-D warnings" cargo doc --locked --offline --workspace --no-deps --features "$ALL_FEATURES" ;;
    deny)       step deny cargo deny --offline --locked --workspace check ;;
    gitleaks)   step gitleaks gitleaks_all ;;
    *)          extra_step "$1" || { echo "unknown step: $1" >&2; printf '%s\tfail\t0\t2\n' "$1" > "/out/steps.d/$1"; } ;;
  esac
}
# clippy_ci [cargo args...]: clippy with -D warnings and the PEDANTIC list of the commit's
# .github/workflows/ci.yml (clippy::pedantic minus the lints it allows), read by
# ci/clippy-pedantic.sh: one list for both CIs. A list it cannot read fails the step.
clippy_ci() {
  local out lints
  out=$(bash /src/ci/clippy-pedantic.sh /src/.github/workflows/ci.yml) || return 2
  mapfile -t lints <<< "$out"
  echo "clippy_ci: -D warnings ${lints[*]}"
  cargo clippy --locked --offline --workspace --all-targets "$@" -- -D warnings "${lints[@]}"
}
# proxy_dev <command...>: x0ne-proxy's tests (ci/proxy-tests.sh, the script of the GitHub job test
# too), then, but after --alone, clippy_ci's lints with dev-node. Not clippy_ci itself: its
# --workspace would lint every crate again with x0ne-sdk's test-anchor on.
proxy_dev() {
  local out lints
  out=$(bash /src/ci/clippy-pedantic.sh /src/.github/workflows/ci.yml) || return 2
  mapfile -t lints <<< "$out"
  "$@" || return 1
  [ "${*: -1}" != --alone ] || return 0
  cargo clippy --locked --offline -p x0ne-proxy --all-targets --features dev-node -- -D warnings "${lints[@]}"
}
# checked <command...>: the command, its output read by ci/host-clock-ran.py as it comes, in the mode
# its last two words ask for: --skip ::host_clock:: (a step of tests at once), absent: no test of
# ci/host-clock-tests.txt ran; ::host_clock:: --test-threads=1 (a step of ALONE, timed), ran: each ran
# once and passed, and nothing else ran. The command's own failure stays the step's. Another
# selection is refused.
checked() {
  local mode
  case "${*: -2}" in
    "--skip ::host_clock::") mode=absent ;;
    "::host_clock:: --test-threads=1") mode=ran ;;
    *) echo "checked: $* selects neither --skip ::host_clock:: nor ::host_clock:: --test-threads=1" >&2; return 2 ;;
  esac
  python3 -I /src/ci/host-clock-ran.py "$mode" /src/ci/host-clock-tests.txt "$@"
}
# timed <step of ALONE>: the step of tests at once it is named after, its command turned by step to
# the tests it skips.
timed() {
  local TIMED=$1
  run_step "${1/-timing/}"
}
# untimed <step> <command...>: the refusal of a step of ALONE whose step of tests at once skips no
# ::host_clock:: at the end of its command.
untimed() {
  echo "step $1 does not end in --skip ::host_clock::: no tests of it to run alone (${*:2})" >&2
  return 2
}
# release_refusal: ci/release-refusal.sh on x0ne-infer built with the release profile and its default
# features. No .deb ships it since 2026-11-04: the CVM image builds it with cuda nvml (x0ne-OS
# scripts/pkg-infer-cuda.sh), which needs nvcc; the release switch is the same code without them.
release_refusal() {
  cargo build --release --locked --offline -p x0ne-infer --bin x0ne-infer || return 2
  bash /src/ci/release-refusal.sh "$CARGO_TARGET_DIR/release/x0ne-infer" || return 1
  step_keys_refusal
}
# step_keys_refusal: the session batch's history of launches (x0ne-infer's step-keys feature) is
# for test builds alone: the lib built with the release profile and the feature must not compile,
# and must say why (x0ne-infer/src/step_keys.rs, x0ne-infer/build.rs; tests/served_build.rs reads
# the first build line), with the profile's debug assertions off (its default) and on: the build script
# judges the profile, whatever the assertions say. Only x0ne-infer is built again in the first
# case: its dependencies are those of the build above. The second, whose dependencies would be
# others, builds in /target/step-keys, which no other step writes: run in /target/release on
# 2026-12-17, the next step there (two-modes) could not find x0ne-infer's lib.
# Then a debug binary with the hook, in that directory too, must serve nothing: exit 88 before
# anything, whatever it is asked. Then (stage 4a) x0ne-infer's lib test binary with the
# feature, in that directory too, whose whole answers of a recording batch name their request: its
# cross-process test runs a TD in a child process and joins its answers to the history file the
# child writes.
step_keys_refusal() {
  local out case rc
  for case in "" "CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true CARGO_TARGET_DIR=/target/step-keys"; do
    # shellcheck disable=SC2086
    if out=$(env $case cargo build --release --locked --offline -p x0ne-infer --lib --features step-keys 2>&1); then
      echo "step-keys: a release build of x0ne-infer with the hook compiled (${case:-the profile as it is})" >&2
      return 1
    fi
    if ! grep -qF "the step-keys hook is for test builds" <<< "$out"; then
      printf '%s\n' "$out" | tail -n 30 >&2
      echo "step-keys: the release build failed, not on the hook's refusal (${case:-the profile as it is})" >&2
      return 1
    fi
    echo "step-keys: a release build with the hook is refused (${case:-the profile as it is})"
  done
  CARGO_TARGET_DIR=/target/step-keys cargo build --locked --offline -p x0ne-infer --bin x0ne-infer --features step-keys || return 2
  for case in "" "--cloud-config /dev/null" "--listen 127.0.0.1:0"; do
    rc=0
    # shellcheck disable=SC2086
    out=$(cd /tmp && timeout 60 /target/step-keys/debug/x0ne-infer $case 2>&1 < /dev/null) || rc=$?
    if [ "$rc" != 88 ] || ! grep -qF "carries the step-keys hook" <<< "$out"; then
      printf '%s\n' "$out" | tail -n 10 >&2
      echo "step-keys: a debug binary with the hook, asked '${case}', exited $rc, not 88 on the hook" >&2
      return 1
    fi
  done
  echo "step-keys: a debug binary with the hook serves nothing (exit 88)"
  CARGO_TARGET_DIR=/target/step-keys cargo test --locked --offline -p x0ne-infer --lib --features step-keys -- session_batch::tests::keys::answers_name_their_request_and_another_process_joins_them_to_the_history --exact || return 1
  echo "step-keys: the test binary with the hook joins a TD's answers to its history from another process"
}
gitleaks_all() {
  gitleaks dir /src --redact --no-banner --exit-code 1 || return 1
  # The merged range, as patches (ci/ci.sh writes it): commit messages and diffs.
  if [ -s /out/range.patch ]; then gitleaks stdin --redact --no-banner --exit-code 1 < /out/range.patch || return 1; fi
}

# lane <steps of the lane...>: the requested steps among them, in the requested order, but a step
# of ALONE, which runs after every lane whatever lane names it.
lane() {
  local s l
  for s in $STEPS; do
    alone "$s" && continue
    for l in "$@"; do [ "$s" = "$l" ] && run_step "$s"; done
  done
}
# alone <step>: whether it is a step of ALONE.
alone() {
  local l
  for l in $ALONE; do [ "$1" = "$l" ] && return 0; done
  return 1
}
in_lanes() {
  local s l
  for s in $STEPS; do
    for l in $LANE_LIGHT $LANE_A $LANE_B $LANE_C $LANE_D $LANE_E $ALONE; do [ "$s" = "$l" ] && continue 2; done
    return 1
  done
}
# run_step_alone <step>: a step of ALONE, run with nothing else in the container.
run_step_alone() {
  if alone "$1"; then run_step "$1"; fi
}

if [ "$LANES" = 1 ] && in_lanes; then
  lane $LANE_LIGHT & light=$!
  lane $LANE_A & a=$!
  CARGO_TARGET_DIR=/target/all lane $LANE_B & b=$!
  lane $LANE_C & c=$!
  lane $LANE_D & d=$!
  lane $LANE_E & e=$!
  wait "$light" "$a" "$b" "$c" "$d" "$e"
  [ -z "$PLAN" ] || plan waited
  for s in $STEPS; do run_step_alone "$s"; done
else
  for s in $STEPS; do run_step "$s"; done
fi
[ -z "$PLAN" ] || exit 0

# steps.tsv in the requested order, whatever the lanes' timing.
rc=0
for s in $STEPS; do
  if [ -s "/out/steps.d/$s" ]; then cat "/out/steps.d/$s"; else printf '%s\tfail\t0\t2\n' "$s"; fi
done > /out/steps.tsv
grep -qv $'\tok\t' /out/steps.tsv && rc=1
[ -n "${RUSTC_WRAPPER:-}" ] && sccache --show-stats > /out/sccache.log 2>&1 || true
exit $rc
