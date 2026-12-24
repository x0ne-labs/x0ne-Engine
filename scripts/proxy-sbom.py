#!/usr/bin/env python3
"""CycloneDX 1.5 JSON of what x0ne-proxy is built from, on stdout.

The components are the lines of `cargo tree -p x0ne-proxy -e normal,build` for the release
target (the crates compiled into the binary or run to build it, features resolved for this
package alone); licenses come from `cargo metadata`, checksums from Cargo.lock. The same
inputs give the same bytes: the serial number is a hash of the content, the time is
SOURCE_DATE_EPOCH. Usage: proxy-sbom.py <tree.txt> <metadata.json> <Cargo.lock>
Run by ci/proxy-pack.sh; tested by ci/tests/proxy-release.sh.
"""
import datetime
import hashlib
import json
import os
import pathlib
import re
import sys
import tomllib
import uuid


def main():
    tree_file, metadata_file, lock_file = sys.argv[1:4]
    packages = json.loads(pathlib.Path(metadata_file).read_text())["packages"]
    meta = {(p["name"], p["version"]): p for p in packages}
    locked = tomllib.loads(pathlib.Path(lock_file).read_text())["package"]
    lock = {(p["name"], p["version"]): p for p in locked}
    seen = set()
    for line in pathlib.Path(tree_file).read_text().splitlines():
        m = re.match(r"^(\S+) v(\S+)", line)
        if not m:
            sys.exit(f"proxy-sbom: unreadable line of cargo tree: {line!r}")
        seen.add((m.group(1), m.group(2)))
    components, root = [], None
    for name, version in sorted(seen):
        p = meta.get((name, version))
        if p is None:
            sys.exit(f"proxy-sbom: {name} {version} is not in cargo metadata")
        registry = (p.get("source") or "").startswith("registry+")
        c = {
            "type": "application" if name == "x0ne-proxy" else "library",
            "bom-ref": f"pkg:cargo/{name}@{version}",
            "name": name,
            "version": version,
            "purl": f"pkg:cargo/{name}@{version}",
        }
        if p.get("license"):
            c["licenses"] = [{"expression": p["license"]}]
        checksum = lock.get((name, version), {}).get("checksum")
        if checksum:
            c["hashes"] = [{"alg": "SHA-256", "content": checksum}]
        if not registry:
            # x0ne's own crates, built from the commit's tree.
            c["properties"] = [{"name": "x0ne:source", "value": "this repository, not a registry"}]
        if name == "x0ne-proxy":
            root = c
        else:
            components.append(c)
    if root is None:
        sys.exit("proxy-sbom: x0ne-proxy is not in its own tree")
    props = [
        {"name": k, "value": os.environ[v]}
        for k, v in (("x0ne:commit", "COMMIT"), ("x0ne:target", "TARGET"),
                     ("x0ne:build-image", "BUILD_IMAGE"), ("x0ne:binary-sha256", "BIN_SHA256"))
        if os.environ.get(v)
    ]
    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": datetime.datetime.fromtimestamp(
                int(os.environ.get("SOURCE_DATE_EPOCH", "0")), datetime.timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tools": [{"name": "scripts/proxy-sbom.py (cargo tree, cargo metadata, Cargo.lock)"}],
            "component": root,
            "properties": props,
        },
        "components": components,
    }
    digest = hashlib.sha256(json.dumps(bom, sort_keys=True).encode()).digest()
    bom["serialNumber"] = "urn:uuid:" + str(uuid.UUID(bytes=digest[:16], version=4))
    json.dump(bom, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


main()
