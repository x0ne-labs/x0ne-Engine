#!/usr/bin/env python3
"""release-values.py [<tree>]: refuse a release whose tree lacks the values of its VM image.

A version is prepared before its image is measured: measurements/<version>.json then names no image
and no register, and x0ne proxy has no pins of the image. The build embeds that file and the
archive packs those pins as they are, so the release workflow asks here first (job verify-tag of
.github/workflows/release.yml, before anything is built). The tree holds when:
  - measurements/<version>.json, for the version of Cargo.toml, names the image x0ne-cvm X.Y.Z and
    its rtmr1 and rtmr2, from a run whose reference the release key signed ("release": true);
  - x0ne-proxy/pins/x0ne-cvm-X.Y.Z/, the newest there, pins at least one model, each with its
    reference of that image, the signature and the log proof; x0ne-proxy/README.md starts the proxy
    on it, and x0ne-proxy/tests/release_pins.rs reads it.
Presence and agreement only: who signed a reference, and whether the log holds it, is verified by
x0ne-proxy/tests/release_pins.rs; the registers are compared with a run by make run-fixtures.

Exit 0 when the tree holds, 1 with one line per reason when it does not, 2 on usage. Reads files,
writes none, no network. Tested by ci/tests/release-values.sh.
"""
import json
import re
import sys
import tomllib
from pathlib import Path

IMAGE = re.compile(r"x0ne-cvm (\d+\.\d+\.\d+)(?: |$)")
PINS = re.compile(r"x0ne-cvm-(\d+)\.(\d+)\.(\d+)")
FILES = ("reference_file", "signature_file", "tlog_proof_file")


def load(path, parse, what):
    """(the parsed file, None), or (None, why not)."""
    try:
        return parse(path.read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return None, "no such file"
    except (OSError, ValueError) as e:
        return None, f"not {what}: {e}"


def measured(tree, version):
    """The image version the measurements file names (or None), and why the file is refused."""
    path = tree / "measurements" / f"{version}.json"
    doc, why = load(path, json.loads, "JSON")
    if why is None and not isinstance(doc, dict):
        why = "not JSON of a measurements file"
    if why:
        return None, [f"{path.name}: {why}"]
    bad = []
    if doc.get("format") != 1 or doc.get("algorithm") != "sha384":
        bad.append("is not of format 1, sha384")
    if doc.get("version") != version:
        bad.append(f"is for version {doc.get('version')}, not {version}")
    if doc.get("signature") is not None:
        bad.append("carries a signature, which x0ne-infer refuses")
    registers = doc.get("registers") or {}
    for name in ("rtmr1", "rtmr2"):
        if name not in registers:
            bad.append(f"names no {name}")
        elif not re.fullmatch(r"[0-9a-f]{96}", str(registers[name])):
            bad.append(f"{name} is not 96 hex digits")
    named = IMAGE.match(str((doc.get("image") or {}).get("name")))
    if not named:
        bad.append("names no image x0ne-cvm X.Y.Z")
    provenance = doc.get("provenance") or {}
    if provenance.get("release") is not True:
        bad.append("is not of a release run (provenance.release)")
    elif not re.fullmatch(r"[0-9A-Fa-f]{40}", str(provenance.get("reference_signed_by"))):
        bad.append("names no release key (provenance.reference_signed_by)")
    return named and named[1], [f"{path.name}: {b}" for b in bad]


def pinned(tree, image):
    """Why the pins x0ne proxy ships are not those of the image."""
    proxy = tree / "x0ne-proxy"
    here = proxy / "pins" / f"x0ne-cvm-{image}"
    if not here.is_dir():
        return [f"x0ne-proxy has no pins of x0ne-cvm {image} (pins/{here.name})"]
    bad = []
    newest = max(tuple(map(int, m.groups())) for d in here.parent.iterdir() if (m := PINS.fullmatch(d.name)))
    newest = ".".join(map(str, newest))
    if newest != image:
        bad.append(f"x0ne-proxy has pins of x0ne-cvm {newest}, later than the measured {image}")
    doc, why = load(here / "pins.toml", tomllib.loads, "TOML")
    models = {} if why else doc.get("models", {})
    if not models:
        bad.append(f"{here.name}/pins.toml: {why or 'pins no model'}")
    for model, pin in sorted(models.items()):
        for key in FILES:
            path = (here / str(pin.get(key, ""))).resolve()
            if not path.is_relative_to(here.resolve()):
                bad.append(f"{here.name}: {model}: {key} is outside its directory")
            elif not path.is_file() or path.stat().st_size == 0:
                bad.append(f"{here.name}: {model}: no {key} ({pin.get(key)})")
            elif key == "reference_file":
                ref, why = load(path, json.loads, "JSON")
                of = {} if why or not isinstance(ref, dict) else ref.get("image") or {}
                if (of.get("name"), of.get("version")) != ("x0ne-cvm", image):
                    bad.append(f"{here.name}: {model}: its reference is of {of.get('name')} {of.get('version')}")
    for name, text in (("README.md", f"--pins pins/{here.name}/pins.toml"),
                       ("tests/release_pins.rs", f'"pins/{here.name}"')):
        body, why = load(proxy / name, str, "text")
        if why or text not in body:
            bad.append(f"x0ne-proxy/{name}: {why or 'does not hold ' + text}")
    return bad


def main(argv):
    tree = Path(argv[1] if len(argv) == 2 else ".")
    cargo, why = load(tree / "Cargo.toml", tomllib.loads, "TOML")
    if len(argv) > 2 or why:
        print(f"usage: ci/release-values.py [<tree>] ({why or 'one tree at most'})", file=sys.stderr)
        return 2
    version = cargo["workspace"]["package"]["version"]
    image, bad = measured(tree, version)
    if image:
        bad += pinned(tree, image)
    for b in bad:
        print(f"release-values: REFUSED {version}: {b}")
    if not bad:
        print(f"release-values: {version} holds the values of x0ne-cvm {image}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
