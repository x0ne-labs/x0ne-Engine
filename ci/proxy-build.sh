#!/bin/sh
# One clean release build of x0ne-proxy for x86_64-unknown-linux-musl, statically linked, in
# the image scripts/proxy-release.sh names (Rust on Alpine, which ships no bash: POSIX sh).
#   ci/proxy-build.sh <source dir> <target dir>
#   ci/proxy-build.sh vendor <source dir>     writes /vendor/crates and /vendor/config.toml
# The build reads its crates from /vendor (cargo vendor --locked --versioned-dirs, the layout
# make ci keeps) and needs no network; `vendor` is the one step that does. The source, the
# target, /vendor and cargo's home are written into the binary under fixed names
# (--remap-path-prefix): the directory of a build leaves no byte in it, which
# scripts/proxy-release.sh proves by building in two. Profile release, the one of every
# delivered binary (Cargo.toml); ci/strip-release.sh strips it after (ci/proxy-pack.sh).
# Writes <target dir>/x86_64-unknown-linux-musl/release/x0ne-proxy, tree.txt (the crates
# compiled in or run to build it), metadata.json and rustc.txt.
set -eu
die() { echo "proxy-build: $*" >&2; exit 2; }
TARGET=x86_64-unknown-linux-musl
mode=build
if [ "${1:-}" = vendor ]; then mode=vendor; shift; set -- "${1:-}" /tmp/target; fi
[ $# = 2 ] && [ -n "$1" ] || die "usage: ci/proxy-build.sh <source dir> <target dir> | vendor <source dir>"
src=$1 target=$2
channel=$(sed -n 's/^channel *= *"\(.*\)"$/\1/p' "$src/rust-toolchain.toml")
[ -n "$channel" ] || die "no channel in $src/rust-toolchain.toml"
# rust-toolchain.toml also asks for clippy and rustfmt, which a build does not need and an
# image without network cannot fetch: the toolchain is named, and must be the image's.
export RUSTUP_TOOLCHAIN="$channel-$TARGET"
export HOME=/tmp/home CARGO_HOME=/tmp/cargo-home CARGO_TARGET_DIR="$target" CARGO_INCREMENTAL=0
mkdir -p "$HOME" "$CARGO_HOME"
case "$(rustc -V)" in
  "rustc $channel "*) ;;
  *) die "the image's compiler is $(rustc -V), rust-toolchain.toml names $channel" ;;
esac
cd "$src"
if [ "$mode" = vendor ]; then
  cargo vendor --locked --versioned-dirs /vendor/crates > /vendor/config.toml
  exit 0
fi
[ -s /vendor/config.toml ] || die "no /vendor/config.toml (ci/proxy-build.sh vendor writes it)"
cp /vendor/config.toml "$CARGO_HOME/config.toml"
export RUSTFLAGS="--remap-path-prefix=$src=x0ne-engine --remap-path-prefix=$target=target --remap-path-prefix=/vendor=vendor --remap-path-prefix=$CARGO_HOME=cargo"
cargo build --release --locked --offline -p x0ne-proxy --bin x0ne-proxy --target "$TARGET" >&2
cargo tree --locked --offline -p x0ne-proxy --target "$TARGET" -e normal,build --prefix none --format "{p}" > "$target/tree.txt"
cargo metadata --locked --offline --format-version 1 > "$target/metadata.json"
rustc -vV > "$target/rustc.txt"
