#!/usr/bin/env python3
"""Whether a step ran the tests held on the host's clock as it must, read from its libtest output.

Usage: python3 -I ci/host-clock-ran.py ran|absent <inventory>[,<inventory>...] [command [argument...]]

With a command, runs it and reads its standard output and its standard error, each printed line by
line as it comes, on the stream it came on. Without one, reads standard input, printed as read, as
the standard output. The inventory
(ci/host-clock-tests.txt) names the tests on the host's clock, one full libtest name a line; blank
lines and lines that begin with `#` are not names.

  ran     a step that runs them alone (ci/inside.sh, ALONE; the workflow's steps "on the host's
          clock"): each test of the inventory ran exactly once and passed (`test <name> ... ok`),
          none was ignored, failed or left out, no other test ran, and the passed counts of the
          runs' result lines add up to the inventory's size.
  absent  a step that skips them (--skip ::host_clock::): no test of the inventory ran.

In both, every line of the output is one of these, whole, or the check fails on it, by its number
and its text (a whitelist, never a prefix):
  - a blank line;
  - `running N test` or `running N tests`, which opens a run;
  - within a run, `test <name> ... ok` (`ok <S.SSSs>` under --report-time) or `test <name> ...
    ignored` (`ignored, <reason>`), <name> a test's path, with libtest's ` - should panic` for such a
    test, or a doctest's `<file>.rs - <item> (line N)`, with rustdoc's ` - compile fail`,
    ` - compile` or ` - should panic`; `test <name> ... FAILED` is read, and fails;
  - within a run, libtest's notice `test <name> has been running for over 60 seconds`;
  - `test result: ok. P passed; 0 failed; I ignored; 0 measured; X filtered out; finished in S.SSs`,
    which closes its run: N test lines before it, its counts theirs (`test result: FAILED. ...` is
    read, and fails).
At least one run, the last closed by its result line: an empty output, or one cut short, fails.

libtest writes none of those on the standard error: a line there that begins with `running` or
`test`, or whose first word is the start of one of them (`runnin`, `te`), fails the check, by its
number and text. Cargo's lines there are indented (`   Compiling`, `     Running`, `   Doc-tests`,
`    Blocking waiting for file lock ...`); the test runner's is allowed whole, as it writes it:
`test-runner: user S.SSS s, sys S.SSS s, wall S.SSS s: <binary>` (ci/test-runner.sh).

Exit: the command's own code when it failed; else 1 when the output fails the check, 0 when it
holds; 2 on a usage error (an inventory missing, empty or naming a test twice).
"""

import re
import subprocess
import sys
import threading

PATH = r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*(?: - should panic)?"
DOCTEST = r"\S+\.rs - .*\(line \d+\)(?: - (?:compile fail|compile|should panic))?"
NAME = rf"(?:{PATH}|{DOCTEST})"
RUNNING = re.compile(r"^running (\d+) tests?$")
TEST = re.compile(
    rf"^test ({NAME}) \.\.\. (?:(ok)(?: <\d+\.\d+s>)?|(ignored)(?:, .+)?|(FAILED)(?: <\d+\.\d+s>)?)$"
)
SLOW = re.compile(rf"^test {NAME} has been running for over 60 seconds$")
RESULT = re.compile(
    r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; "
    r"\d+ filtered out; finished in \d+\.\d+s$"
)
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RUNNER = re.compile(r"^test-runner: user \d+\.\d+ s, sys \d+\.\d+ s, wall \d+\.\d+ s: \S+$")
KEYWORDS = ("running", "test")


def inventory(paths):
    """The names of the inventories at `paths` (`,` between two), in their order."""
    names = []
    for path in paths.split(","):
        with open(path, encoding="utf-8") as f:
            named = [l.strip() for l in f]
        named = [n for n in named if n and not n.startswith("#")]
        if not named:
            raise ValueError(f"{path} names no test")
        names += named
    if len(set(names)) != len(names):
        raise ValueError("names a test twice")
    return names


def runs_of(lines):
    """The libtest runs of `lines`: their result lines, the tests they ran (name: what libtest said
    of it, each time it said it), and every line that breaks the grammar."""
    problems, results, ran, run = [], [], {}, None
    for no, line in enumerate(lines, 1):
        if line == "":
            continue
        opens, result, test = RUNNING.match(line), RESULT.match(line), TEST.match(line)
        if opens:
            if run:
                problems.append(f"stdout line {run[0]}: its run never ended before line {no} began "
                                f"another: the output is cut")
            run = [no, int(opens.group(1)), {"ok": 0, "FAILED": 0, "ignored": 0}]
        elif run and result:
            start, announced, said = run
            printed = sum(said.values())
            if printed != announced:
                problems.append(f"stdout line {start}: its run announced {announced} tests and printed "
                                f"{printed} before its result")
            counts = tuple(int(c) for c in result.group(2, 3, 4, 5))
            if counts != (said["ok"], said["FAILED"], said["ignored"], 0):
                problems.append(f"stdout line {no}: its result counts {counts} (passed, failed, ignored, "
                                f"measured), its run printed {said['ok']} ok, {said['FAILED']} "
                                f"failed, {said['ignored']} ignored")
            results.append(result)
            run = None
        elif run and test:
            status = test.group(2) or test.group(3) or test.group(4)
            run[2][status] += 1
            ran.setdefault(test.group(1), []).append(status)
        elif run and SLOW.match(line):
            pass
        elif result or test or SLOW.match(line):
            problems.append(f"stdout line {no}: `{line}` is outside any libtest run")
        elif line.startswith(("running", "test ")):
            problems.append(f"stdout line {no}: `{line}` starts like a libtest line and does not parse")
        else:
            problems.append(f"stdout line {no}: `{line}` is no line of a libtest run")
    if run:
        problems.append(f"stdout line {run[0]}: its run never ended: the output is cut")
    return results, ran, problems


def on_stderr(lines):
    """The libtest lines among the standard error's `lines`, one problem each."""
    problems = []
    for no, line in enumerate(lines, 1):
        line = ANSI.sub("", line)
        first = line.split(" ", 1)[0]
        cut = first != "" and any(k.startswith(first) for k in KEYWORDS)
        if (line.startswith(KEYWORDS) or cut) and not RUNNER.match(line):
            problems.append(f"stderr line {no}: `{line}` is a libtest line on the standard error")
    return problems


def judge(mode, names, lines, errors=()):
    """What breaks the check in `lines` (the standard output) and `errors` (the standard error),
    one problem each; none when it holds."""
    lines = [ANSI.sub("", l) for l in lines]
    results, ran, problems = runs_of(lines)
    problems += on_stderr(errors)
    if not results and not problems:
        problems.append("no libtest result line: the tests did not run, or the output is empty")
    bad = sorted({m.group(1) for m in results if m.group(1) != "ok"})
    if bad:
        problems.append(f"a test result is {', '.join(bad)}")
    if mode == "ran":
        passed = sum(int(m.group(2)) for m in results)
        if passed != len(names):
            problems.append(f"{passed} tests passed, the inventory holds {len(names)}")
        for name in names:
            got = ran.get(name, [])
            if got != ["ok"]:
                problems.append(f"{name}: {', '.join(got) or 'not run'} (want one ok)")
        for name in ran:
            if name not in names:
                problems.append(f"{name}: ran, and is not in the inventory")
    else:
        for name in names:
            if name in ran:
                problems.append(f"{name}: ran in a step that skips the tests on the host's clock")
    return problems


def pump(source, sink, lines):
    """Each line of `source` written to `sink` as it comes, and kept in `lines`."""
    for raw in source:
        sink.write(raw)
        sink.flush()
        lines.append(raw.decode("utf-8", "replace").rstrip("\r\n"))


def main(argv):
    if len(argv) < 3 or argv[1] not in ("ran", "absent"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    mode, path, command = argv[1], argv[2], argv[3:]
    try:
        names = inventory(path)
    except (OSError, ValueError) as e:
        print(f"host-clock-ran: {path}: {e}", file=sys.stderr)
        return 2
    lines, errors, code = [], [], 0
    if command:
        try:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            print(f"host-clock-ran: {command[0]}: {e}", file=sys.stderr)
            return 127
        err = threading.Thread(target=pump, args=(proc.stderr, sys.stderr.buffer, errors))
        err.start()
        pump(proc.stdout, sys.stdout.buffer, lines)
        err.join()
        code = proc.wait()
        if code < 0:
            code = 128 - code
    else:
        pump(sys.stdin.buffer, sys.stdout.buffer, lines)
    problems = judge(mode, names, lines, errors)
    for p in problems:
        print(f"host-clock-ran: {mode}: {p}", file=sys.stderr)
    if not problems:
        what = "ran once each and passed, and no other test ran" if mode == "ran" else "ran none"
        print(f"host-clock-ran: {mode}: holds: of the {len(names)} tests of {path}, it {what}",
              file=sys.stderr)
    if code:
        return code
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
