#!/usr/bin/env python3
"""The release notes of one x0ne-proxy build, on stdout: facts of the build, from its
environment (NAME, VERSION, COMMIT, TARGET, BUILD_IMAGE, BIN_SHA256, SOURCE_DATE_EPOCH) and
from what the build wrote. Without one of them, no notes.
Usage: proxy-release-notes.py <rustc.txt> <SBOM> <pins directory>
Run by ci/proxy-pack.sh; tested by ci/tests/proxy-release.sh.
"""
import datetime
import json
import os
import pathlib
import sys

e = os.environ
rustc = pathlib.Path(sys.argv[1]).read_text().splitlines()[0]
crates = len(json.loads(pathlib.Path(sys.argv[2]).read_text())["components"])
# The images the commit holds pins of: the names of x0ne-proxy/pins/'s directories.
pins = ", ".join(f"`pins/{d.name}/`" for d in sorted(pathlib.Path(sys.argv[3]).iterdir()) if d.is_dir())
day = datetime.datetime.fromtimestamp(int(e["SOURCE_DATE_EPOCH"]), datetime.timezone.utc).strftime("%Y-%m-%d")
print(f"""# x0ne-proxy {e['VERSION']}

Preview. Commit {e['COMMIT']} ({day}) of x0ne Engine's repository.

## Read this first

- Not end-to-end confidential as a whole: README.md says what the proxy verifies and what
  it does not.
- These notes state how the binary was built. README.md, "Status", states what it has been
  run against.
- The files of this build are not signed. A release is these files listed in the
  `SHA256SUMS` of x0ne Engine's release, and the maintainer's signature of that list.

## Files

- `{e['NAME']}.tar.gz`: `x0ne-proxy` (static, {e['TARGET']}), `README.md`, `SECURITY.md`,
  `pins.example.toml`, the pins the commit holds ({pins or 'none'}), `proxy-pins.py`, which
  writes the pins of another image, these notes, and the licenses: `LICENSE`,
  `LICENSING.md`, `NOTICE`, `THIRD_PARTY_LICENSES.html`.
- `{e['NAME']}-debug.tar.gz`: the debug file of the binary, by build-id.
- `x0ne-proxy.cdx.json`: the SBOM (CycloneDX 1.5): x0ne-proxy and the {crates} crates it is
  built from.

## Build

- Binary sha256: `{e['BIN_SHA256']}`, the same from two clean builds in two different
  directories.
- Compiler: {rustc}, target {e['TARGET']}, statically linked, without the `dev-node`
  feature.
- Image: `{e['BUILD_IMAGE']}`, without network, on the crates Cargo.lock names.
- To rebuild: `scripts/proxy-release.sh <a new directory> {e['COMMIT']}` in a clone of the
  repository, and compare the sha256.""")
