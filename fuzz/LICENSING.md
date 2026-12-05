# Licensing of the fuzz workspace

This workspace (fuzz/README.md) is under the license of the server, as the
root's [LICENSING.md](../LICENSING.md) states it: the GNU Affero General Public
License, version 3 only, with the additional permission for NVIDIA's
libraries, both in the root [LICENSE](../LICENSE). It is never built by the
root's workspace and never shipped.
`x0ne-infer/tests/licensing.rs` reads the table below with the root's.

## The crates

| Crate | Directory | License | What it is |
|---|---|---|---|
| `x0ne-engine-fuzz` | `fuzz` | AGPL-3.0-only | coverage-guided fuzz targets (cargo-fuzz, libFuzzer) for the parsers that read bytes from the network |
