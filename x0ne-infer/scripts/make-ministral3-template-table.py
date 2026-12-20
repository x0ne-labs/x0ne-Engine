#!/usr/bin/env python3
"""What the release's own chat template refuses and writes, on a table of
text-only conversations, as transformers renders them: the fixture
x0ne-infer/tests/arch/ministral3_template_table.json of the test
arch::tests::ministral3_refuses_what_its_template_refuses.

usage: make-ministral3-template-table.py <model dir> <out.json>

<model dir> holds tokenizer.json, tokenizer_config.json and
chat_template.jinja of mistralai/Ministral-3-14B-Instruct-2512-BF16 at the
catalog's revision. No network. Run with transformers 5.27.0 (x0ne Core's
reference image, refs/requirements-tf5.txt).

The table: every conversation of one to three messages whose roles are
among system, user, assistant, developer, tool and one the template does not
know, each message empty or not (1 884 conversations), then every
conversation of four messages, none empty, among system, user and assistant
(81). For each, `raises` (the template's own message) when
apply_chat_template raises; else `text`, with the default system block taken
out (it holds the day's date, and the Engine's Core path adds none) and
`default_system_added`. When the conversation holds a developer or a tool
message, `text_as_user` is what the template writes, or `raises_as_user`
what it raises, once those roles are written user: the Engine's reading of
them.
"""
import hashlib
import itertools
import json
import sys

import transformers
from transformers import AutoTokenizer

ROLES = ["system", "user", "assistant", "developer", "tool", "observer"]
DEFAULT_OPEN, DEFAULT_CLOSE = "<s>[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"


def render(tok, messages):
    """("text", text, default_added) or ("raises", message)."""
    try:
        text = tok.apply_chat_template(messages, tokenize=False)
    except Exception as e:  # raise_exception: jinja2's TemplateError
        return ("raises", str(e))
    added = messages[0]["role"] not in ("system", "developer")
    if added:
        assert text.startswith(DEFAULT_OPEN), text[:80]
        end = text.index(DEFAULT_CLOSE) + len(DEFAULT_CLOSE)
        assert "You are Ministral-3-14B-Instruct-2512" in text[:end]
        text = "<s>" + text[end:]
    return ("text", text, added)


def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    table = []
    for n in (1, 2, 3):
        for roles in itertools.product(ROLES, repeat=n):
            for empty in itertools.product((False, True), repeat=n):
                table.append([
                    {"role": r, "content": "" if e else f"m{i}"}
                    for i, (r, e) in enumerate(zip(roles, empty))
                ])
    for roles in itertools.product(["system", "user", "assistant"], repeat=4):
        table.append([{"role": r, "content": f"m{i}"} for i, r in enumerate(roles)])
    cases = []
    for messages in table:
        r = render(tok, messages)
        case = {"messages": messages}
        if r[0] == "raises":
            case["raises"] = r[1]
        else:
            case["text"], case["default_system_added"] = r[1], r[2]
            if any(m["role"] in ("developer", "tool") for m in messages):
                mapped = [
                    {"role": "user" if m["role"] in ("developer", "tool") else m["role"],
                     "content": m["content"]}
                    for m in messages
                ]
                rm = render(tok, mapped)
                if rm[0] == "raises":
                    case["raises_as_user"] = rm[1]
                else:
                    case["text_as_user"] = rm[1]
        cases.append(case)

    def sha(name):
        with open(f"{model_dir}/{name}", "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    doc = {
        "what": __doc__.strip().split("\n\n")[0].replace("\n", " "),
        "repository": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "revision": "e4cc03482199411cf0051723b3303e2c6a93c8b6",
        "transformers": transformers.__version__,
        "files": [
            {"file": n, "sha256": sha(n)}
            for n in ("chat_template.jinja", "tokenizer_config.json")
        ],
        "cases": cases,
    }
    with open(out, "w") as f:
        json.dump(doc, f, ensure_ascii=True, indent=0, separators=(",", ":"))
        f.write("\n")
    raised = sum("raises" in c for c in cases)
    print(f"{len(cases)} conversations, {raised} refused by the template")
    for msg in sorted({c["raises"] for c in cases if "raises" in c}):
        print("  ", msg, sum(c.get("raises") == msg for c in cases))


if __name__ == "__main__":
    main()
