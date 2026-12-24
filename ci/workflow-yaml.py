#!/usr/bin/env python3
"""workflow-yaml.py <file>...: refuse a workflow line that GitHub cannot parse.

A plain (unquoted) YAML value may hold no ": " and may not end in ":"; GitHub
then rejects the whole file and runs none of its jobs. The image of make ci
has no YAML parser: this reads that rule and tabs in the indentation, and
nothing else of YAML. Exit 0, or 1 with file:line for each refused line.
"""
import re
import sys

KEY = re.compile(r"^(?:- +)*[A-Za-z0-9_.$/@-]+:(?: +|$)")
BLOCK = re.compile(r"^(?:[!&]\S+ +)*[|>][0-9+-]*(?: +#.*)?$")


def refused(text):
    """(line number, reason) of each refused line."""
    found, block = [], None
    for number, line in enumerate(text.split("\n"), 1):
        body = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if block is not None:
            if not body or indent > block:
                continue
            block = None
        if not body or body.startswith("#"):
            continue
        if line[indent] == "\t":
            found.append((number, "a tab in the indentation"))
            continue
        key = KEY.match(body)
        value = body[key.end():] if key else re.sub(r"^(?:- +)+", "", body)
        if BLOCK.match(value):
            # The text of a block belongs to its key, which a "- " before it moves right.
            block = indent + (len(re.match(r"^(?:- +)*", body).group()) if key else 0)
            continue
        if not value or value[0] in "\"'[{&*!#":
            continue
        plain = re.split(r"\s#", value, maxsplit=1)[0].rstrip()
        if re.search(r":\s", plain) or plain.endswith(":"):
            found.append((number, "a plain value holds ': ' or ends in ':'; write it as a block (|)"))
    return found


def main(paths):
    if not paths:
        print("workflow-yaml: no file given", file=sys.stderr)
        return 2
    bad = 0
    for path in paths:
        with open(path, encoding="utf-8") as file:
            for number, reason in refused(file.read()):
                print(f"{path}:{number}: {reason}")
                bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
