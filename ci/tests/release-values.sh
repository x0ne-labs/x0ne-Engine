#!/usr/bin/env bash
# Tests of ci/release-values.py, the step of .github/workflows/release.yml (job verify-tag) that
# refuses a tag whose tree lacks its VM image's values: on trees made here, one empty as this
# repository leaves it before a measured run, one filled with made-up values, and one per reason to
# refuse. The step is read from the workflow and run, never copied. No network, no container.
# Run by ci/tests/ci-sh.sh, or by hand: bash ci/tests/release-values.sh. Exit 0 or 1.
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
GATE=$SRC/ci/release-values.py
WF=$SRC/.github/workflows/release.yml
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
FAILS=0
pass() { printf 'ok    %s\n' "$1"; }
fail() { printf 'FAIL  %s: %s\n' "$1" "$2"; FAILS=$((FAILS + 1)); }

V=9.9.9-beta.10 I=7.7.7
R1=$(printf 'a1%.0s' $(seq 48)) R2=$(printf 'b2%.0s' $(seq 48)) KEY=$(printf 'C3%.0s' $(seq 20))
# empty <dir>: the tree of version $V before its image is measured; the image before has its pins.
empty() {
  local d=$1
  mkdir -p "$d/measurements" "$d/ci" "$d/x0ne-proxy/tests"
  cp "$GATE" "$d/ci/" 2>/dev/null || true
  printf '[workspace.package]\nversion = "%s"\n' "$V" > "$d/Cargo.toml"
  printf '{\n  "format": 1,\n  "version": "%s",\n  "algorithm": "sha384",\n  "image": null,\n  "registers": {},\n  "signature": null\n}\n' "$V" > "$d/measurements/$V.json"
  image_pins "$d" 7.7.6
}
# image_pins <dir> <image>: pins of an image, named by the README and by the test of the pins.
image_pins() {
  local d=$1/x0ne-proxy p=$1/x0ne-proxy/pins/x0ne-cvm-$2
  mkdir -p "$p/m_1"
  printf '{"image":{"name":"x0ne-cvm","version":"%s"}}\n' "$2" > "$p/m_1/reference.json"
  echo made-up > "$p/m_1/reference.json.sig"; echo made-up > "$p/m_1/reference.json.tlog-proof"
  printf '[models."m:1"]\ndigest_hex = "00"\nreference_file = "m_1/reference.json"\nsignature_file = "m_1/reference.json.sig"\ntlog_proof_file = "m_1/reference.json.tlog-proof"\n' > "$p/pins.toml"
  printf 'x0ne-proxy \\\n  --pins pins/x0ne-cvm-%s/pins.toml\n' "$2" > "$d/README.md"
  printf '    dir: "pins/x0ne-cvm-%s",\n' "$2" >> "$d/tests/release_pins.rs"
}
# full <dir>: the same tree once the values are in. Every value is made up here.
full() {
  empty "$1"; image_pins "$1" "$I"
  printf '{"algorithm":"sha384","format":1,"image":{"name":"x0ne-cvm %s (tar 00000000, run 2000-01-01)"},"provenance":{"reference_signed_by":"%s","release":true},"registers":{"rtmr1":"%s","rtmr2":"%s"},"signature":null,"version":"%s"}\n' \
    "$I" "$KEY" "$R1" "$R2" "$V" > "$1/measurements/$V.json"
}
# check <name> <want exit> <text the output must hold> <tree>
check() {
  local name=$1 want=$2 text=$3 rc=0 out
  out=$(python3 -I "$GATE" "$4" 2>&1) || rc=$?
  if [ "$rc" != "$want" ]; then fail "$name" "exit $rc, want $want: $(tr '\n' ' ' <<<"$out")"
  elif ! grep -qF -- "$text" <<<"$out"; then fail "$name" "no \"$text\" in: $(tr '\n' ' ' <<<"$out")"
  else pass "$name (exit $rc)"; fi
}
# broken <name> <text> <command>: the full tree, then the command run in it, is refused.
broken() {
  local d=$T/$1; full "$d"; (cd "$d" && bash -c "$3")
  check "$1" 1 "$2" "$d"
}

empty "$T/empty"; check empty-slot 1 'names no rtmr1' "$T/empty"
check empty-slot-says-the-proxy 1 'names no image' "$T/empty"
full "$T/full"; check full 0 "x0ne-cvm $I" "$T/full"

M=measurements/$V.json P=x0ne-proxy/pins/x0ne-cvm-$I
broken no-file 'no such file' "rm $M"
broken not-json 'not JSON' "echo '{' > $M"
broken other-version 'is for version' "sed -i 's/$V/$V.1/' $M"
broken no-rtmr2 'names no rtmr2' "sed -i 's/\"rtmr2\"/\"rtmr3\"/' $M"
broken short-register 'rtmr1 is not 96 hex' "sed -i 's/$R1/a1a1/' $M"
broken signature 'carries a signature' "sed -i 's/\"signature\":null/\"signature\":\"x\"/' $M"
broken test-provenance 'not of a release run' "sed -i 's/\"release\":true/\"release\":false/' $M"
broken test-key 'names no release key' "sed -i 's/$KEY/test-archive-key/' $M"
broken no-provenance 'not of a release run' "sed -i 's/\"provenance\"/\"note\"/' $M"
broken image-unnamed 'names no image' "sed -i 's/x0ne-cvm $I (/an image (/' $M"
broken no-pins "no pins of x0ne-cvm $I" "rm -r $P"
broken pins-of-a-later-image 'has pins of x0ne-cvm 7.7.10' "cp -r $P x0ne-proxy/pins/x0ne-cvm-7.7.10"
broken pins-no-model 'pins no model' ": > $P/pins.toml"
broken pins-no-proof 'reference.json.tlog-proof' ": > $P/m_1/reference.json.tlog-proof"
broken pins-outside 'outside its directory' "sed -i 's|m_1/reference.json\"|../x0ne-cvm-7.7.6/m_1/reference.json\"|' $P/pins.toml"
broken pins-of-another-image 'is of x0ne-cvm 7.7.6' "cp x0ne-proxy/pins/x0ne-cvm-7.7.6/m_1/reference.json $P/m_1/"
broken readme-behind 'x0ne-proxy/README.md' "sed -i 's/$I/7.7.6/' x0ne-proxy/README.md"
broken pins-untested 'release_pins.rs' "sed -i '/$I/d' x0ne-proxy/tests/release_pins.rs"
check no-tree 2 'usage' "$T/none"

# The workflow's own step, in the job that every other job of the release waits for.
awk '/^  [a-z-]+:$/ { job = $1 }
  job == "verify-tag:" && index($0, "- name: The tree holds the values of its VM image") { found = 1; next }
  found && /^ *- (name|uses):/ { exit }
  found && /^ *run: / { sub(/^ *run: /, ""); print; exit }' "$WF" > "$T/step.sh"
if [ ! -s "$T/step.sh" ]; then fail workflow "no such step in the job verify-tag of release.yml"
elif (cd "$T/empty" && bash "$T/step.sh" > "$T/step.out" 2>&1); then fail workflow "the step takes the empty slot"
elif ! (cd "$T/full" && bash "$T/step.sh" > "$T/step.out" 2>&1); then fail workflow "the step refuses the full tree: $(tr '\n' ' ' < "$T/step.out")"
elif ! grep -qx '    needs: verify-tag' "$WF"; then fail workflow "the build does not wait for verify-tag"
else pass "workflow: the step of verify-tag refuses the empty slot and takes the full tree"; fi

# This tree: an empty slot is refused; a file with anything in it must hold whole, or make ci is red.
version=$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$SRC/Cargo.toml" | head -n 1)
own=$SRC/measurements/$version.json
if grep -Eq '"image": *null' "$own" && grep -Eq '"registers": *\{ *\}' "$own"; then
  check "this tree: $version waits for its values" 1 'names no rtmr1' "$SRC"
else check "this tree: $version has its values" 0 "$version" "$SRC"; fi

[ "$FAILS" = 0 ] || { echo "release-values: $FAILS failed"; exit 1; }
echo "release-values: all passed"
