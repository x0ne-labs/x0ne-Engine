#!/usr/bin/env python3
"""x0ne-proxy's pins, from a published pins.json (the one x0ne's chat page serves).

    python3 -I x0ne-proxy/scripts/proxy-pins.py <pins.json> <new directory>
        [--consistency <file> --log-memory-dir <directory>]

Writes <new directory>/pins.toml and, per model, <model>/reference.json, its signature and its log
proof: the same bytes the pins.json holds, in the files x0ne-proxy reads (--pins). Nothing is
verified here: x0ne-proxy verifies the reference under the release key and the transparency log
compiled into it, whatever wrote these files. The model's digest and the choice of the image are
not signed: they are what you pin, taken from the pins.json as given.

The two options go together, for a proxy whose --log-memory-dir holds a checkpoint the log has
grown past. The file is the log's consistency proof from the size kept there. It is copied beside
the pins, and pins-once.toml names it, for the models kept at that size alone: x0ne-proxy starts
on those pins once, which moves its memory to the log's size, then on pins.toml, the same as
without the options. That memory is read here, never written.

Refused, with nothing written: a directory that exists, development pins, a field missing, unknown
or of another shape, an attestation other than "cpu+gpu" (x0ne-proxy's pins name no other), a
reference that is not JSON, a signature that is not a binary OpenPGP signature in base64, a log
proof of another format, two models whose directory names are the same; a consistency proof that
is not a regular file, is over x0ne-proxy's bound, is not UTF-8 or does not begin with
"old <size>", a size no model is kept at, a memory that does not read.
"""
import base64
import binascii
import hashlib
import json
import os
import re
import shlex
import sys

DIGEST = re.compile(r"[0-9a-f]{64}")
MACHINE = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
FIELDS = {"reference_json", "reference_sig_b64", "reference_tlog_proof", "machine_type", "model_digest_hex", "attest"}
PROOF_HEAD = "c2sp.org/tlog-proof@v1\n"
# The first byte of a signature packet: old format with a one or two byte length, new format.
SIGNATURE_HEADS = (0x88, 0x89, 0xC2)
# The most x0ne-proxy reads of a consistency proof (src/release.rs, CONSISTENCY_MAX_BYTES).
CONSISTENCY_MAX_BYTES = 69_632
OLD = re.compile(rb"old (0|[1-9][0-9]{0,19})\n")
# A checkpoint kept by x0ne-proxy: the log's name, then its size.
KEPT = re.compile(rb"[^\n]+\n(0|[1-9][0-9]{0,19})\n")
OPTIONS = ("--consistency", "--log-memory-dir")
USAGE = "usage: proxy-pins.py <pins.json> <new directory> [--consistency <file> --log-memory-dir <directory>]"


class Refused(Exception):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def directory(model):
    """The model's directory: its name, anything but letters, digits, '.' and '-' as '_'."""
    return re.sub(r"[^A-Za-z0-9.-]", "_", model)


def pin(model, p):
    if not isinstance(model, str) or not MODEL.fullmatch(model):
        raise Refused(f"model {model!r}: not a model's name")
    if not isinstance(p, dict) or set(p) != FIELDS:
        got = sorted(p) if isinstance(p, dict) else type(p).__name__
        raise Refused(f"model {model}: its pin holds {got}, not {sorted(FIELDS)}")
    if any(not isinstance(v, str) for v in p.values()):
        raise Refused(f"model {model}: a field of its pin is not a string")
    if p["attest"] != "cpu+gpu":
        raise Refused(f"model {model}: attest {p['attest']!r}: x0ne-proxy's pins are for \"cpu+gpu\" alone")
    if not DIGEST.fullmatch(p["model_digest_hex"]):
        raise Refused(f"model {model}: model_digest_hex is not 64 lowercase hex digits")
    if not MACHINE.fullmatch(p["machine_type"]):
        raise Refused(f"model {model}: machine_type {p['machine_type']!r} is not a machine type")
    try:
        reference = json.loads(p["reference_json"])
        image = reference["image"]
        said = f"{image['name']} {image['version']}"
    except (ValueError, KeyError, TypeError):
        raise Refused(f"model {model}: reference_json is not a reference (JSON, with image.name and image.version)") from None
    try:
        signature = base64.b64decode(p["reference_sig_b64"], validate=True)
    except binascii.Error:
        raise Refused(f"model {model}: reference_sig_b64 is not base64") from None
    if not signature or signature[0] not in SIGNATURE_HEADS:
        raise Refused(f"model {model}: reference_sig_b64 is not a binary OpenPGP signature")
    if not p["reference_tlog_proof"].startswith(PROOF_HEAD):
        raise Refused(f"model {model}: reference_tlog_proof does not begin with {PROOF_HEAD.strip()}")
    return {
        "digest": p["model_digest_hex"],
        "machine": p["machine_type"],
        "image": said,
        "files": {
            "reference.json": p["reference_json"].encode("utf-8"),
            "reference.json.sig": signature,
            "reference.json.tlog-proof": p["reference_tlog_proof"].encode("utf-8"),
        },
    }


def pins(source):
    try:
        published = json.loads(source)
    except ValueError:
        raise Refused("the pins are not JSON") from None
    if not isinstance(published, dict) or set(published) - {"models", "development"}:
        raise Refused("the pins hold something else than models")
    if published.get("development", False) is not False:
        raise Refused("development pins: a simulated node's, never a real node's")
    models = published.get("models")
    if not isinstance(models, dict) or not models:
        raise Refused("no model in the pins")
    out, seen = {}, {}
    for model in sorted(models):
        d = directory(model)
        if d in seen:
            raise Refused(f"models {seen[d]} and {model}: one directory name, {d}")
        seen[d] = model
        out[model] = pin(model, models[model])
    return out


def consistency(path):
    """The proof in the file, and the size of the log it starts from. x0ne-proxy verifies it."""
    if not os.path.isfile(path):
        raise Refused(f"{path}: not a file")
    try:
        with open(path, "rb") as f:
            proof = f.read(CONSISTENCY_MAX_BYTES + 1)
    except OSError as e:
        raise Refused(f"{path}: {e.strerror}") from None
    if len(proof) > CONSISTENCY_MAX_BYTES:
        raise Refused(f"{path}: over {CONSISTENCY_MAX_BYTES} bytes")
    try:
        proof.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused(f"{path}: not UTF-8") from None
    old = OLD.match(proof)
    if not old:
        raise Refused(f'{path}: not a consistency proof: it does not begin with "old <size>"')
    return proof, int(old[1])


def kept_sizes(folder, models):
    """Per model, the size of the log's checkpoint x0ne-proxy keeps in its --log-memory-dir, None
    without one: the file's name is src/proxy.rs's (memory_file). Read, never written."""
    if not os.path.isdir(folder):
        raise Refused(f"{folder}: not a directory")
    sizes = {}
    for model in models:
        path = os.path.join(folder, f"log-memory-{directory(model)}-{sha256(model.encode())[:8]}.note")
        try:
            with open(path, "rb") as f:
                kept = KEPT.match(f.read(4096))
        except FileNotFoundError:
            sizes[model] = None
            continue
        except OSError as e:
            raise Refused(f"{path}: {e.strerror}") from None
        if not kept:
            raise Refused(f"{path}: not a checkpoint")
        sizes[model] = int(kept[1])
    return sizes


def toml(source, models, proof=None):
    lines = [
        "# x0ne-proxy's pins (--pins), written by scripts/proxy-pins.py from a pins.json of sha256",
        f"# {sha256(source)}. Paths are relative to this file.",
    ]
    if proof:
        lines += [
            "# For one start only: the models kept at the proof's size, no others. Stop x0ne-proxy at",
            "# READY, then start it on pins.toml.",
        ]
    for model, p in models.items():
        d = directory(model)
        lines += [
            "",
            f"# {p['image']}: reference.json of sha256 {sha256(p['files']['reference.json'])}.",
            f'[models."{model}"]',
            f'digest_hex = "{p["digest"]}"',
            f'reference_file = "{d}/reference.json"',
            f'signature_file = "{d}/reference.json.sig"',
            f'tlog_proof_file = "{d}/reference.json.tlog-proof"',
            f'machine_type = "{p["machine"]}"',
        ]
        if proof:
            lines.append(f'consistency_file = "{proof}"')
    return ("\n".join(lines) + "\n").encode("utf-8")


def write(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        os.fchmod(f.fileno(), 0o644)


def arguments(argv):
    """The two paths and the options given, both or neither; None when they are not that."""
    paths, options, words = [], {}, iter(argv)
    for word in words:
        if word not in OPTIONS:
            paths.append(word)
            continue
        value = next(words, None)
        if value is None or word in options:
            return None
        options[word] = value
    return (paths, options) if len(paths) == 2 and len(options) in (0, 2) else None


def main(argv):
    given = arguments(argv)
    if given is None:
        print(USAGE, file=sys.stderr)
        return 2
    argv, options = given
    try:
        with open(argv[0], "rb") as f:
            source = f.read()
    except OSError as e:
        print(f"proxy-pins: {argv[0]}: {e.strerror}", file=sys.stderr)
        return 1
    try:
        models = pins(source)
        if options:
            memory = options["--log-memory-dir"]
            proof, old = consistency(options["--consistency"])
            sizes = kept_sizes(memory, models)
            once = {model: p for model, p in models.items() if sizes[model] == old}
            if not once:
                raise Refused(f"no model is kept at size {old} in {memory}: this proof is for no start of yours")
    except Refused as e:
        print(f"proxy-pins: refused: {e}", file=sys.stderr)
        return 1
    out = argv[1]
    try:
        os.mkdir(out, 0o755)
    except OSError as e:
        print(f"proxy-pins: {out}: {e.strerror}: a new directory is wanted", file=sys.stderr)
        return 1
    os.chmod(out, 0o755)
    for model, p in models.items():
        d = os.path.join(out, directory(model))
        os.mkdir(d, 0o755)
        os.chmod(d, 0o755)
        for name, data in p["files"].items():
            write(os.path.join(d, name), data)
            print(f"{directory(model)}/{name}  sha256 {sha256(data)}  {len(data)} bytes")
        print(f"{model}: {p['image']}, {p['machine']}, digest {p['digest']}")
    write(os.path.join(out, "pins.toml"), toml(source, models))
    print(f"pins.toml  for {len(models)} model(s); x0ne-proxy --pins {os.path.join(out, 'pins.toml')}")
    if options:
        name = f"log-consistency-{old}"
        write(os.path.join(out, name), proof)
        print(f"{name}  sha256 {sha256(proof)}  {len(proof)} bytes")
        write(os.path.join(out, "pins-once.toml"), toml(source, once, name))
        print(f"pins-once.toml  for {len(once)} model(s), kept at size {old}")
        for model in models:
            if model not in once:
                kept = "no checkpoint kept" if sizes[model] is None else f"kept at size {sizes[model]}"
                print(f"{model}: {kept}: not in pins-once.toml")
        first, then = (shlex.quote(os.path.join(out, f)) for f in ("pins-once.toml", "pins.toml"))
        others = sorted({sizes[m] for m in models if m not in once and sizes[m] is not None})
        if others:
            print("Update each older checkpoint first. Stop at READY after each update. Then start with pins.toml.")
            print(f"Each start takes your other options. Start 1 below updates the models kept at size {old}.")
            for size in others:
                print(f"For size {size}: run proxy-pins.py again with the log's consistency proof from that size, "
                      "into a new directory, and do its start 1.")
        else:
            print("Two starts, in this order, each with your other options:")
        print(f"1. x0ne-proxy --pins {first} --log-memory-dir {shlex.quote(memory)}  # one start only: stop it at "
              "READY")
        print(f"2. x0ne-proxy --pins {then} --log-memory-dir {shlex.quote(memory)}  # this start and every one after")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
