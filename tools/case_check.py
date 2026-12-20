#!/usr/bin/env python3
"""Static preflight of tools/verify.sh: what a case checks is produced by
tests the guest's test runner selects for that case.

Usage: case_check.py < CASES      (run from the repository root)

CASES has one line per case: "<case> <suite> <boot case> <test>...", the
case's suite (own or full), the case name its boots carry (case= on the
command line: the case itself or its tests_of) and its requires_tests.
The selection is guest/test/runner.mlir's: a test runs in boot case B
when its `test.cases` list names B, or, without a list (a generic test),
when the case is suite=full.  Test attributes are read from the sources
under guest/test (the `func.func @test_*() -> i64 attributes {...}` line
r0-gen tests reads).

Two rules:
  required  every test in requires_tests is selected for the case;
  printed   every line the case file greps for (a single-quoted grep
            pattern in tools/cases/<case>.sh: check(), helper(), run())
            whose leading literal text a guest test module prints is
            printed by some test selected for the case.  A test prints a
            string when its function, or a function of its module it
            calls (transitively), takes the address of a string constant
            (llvm.mlir.global ... constant @g("...")) whose text, up to
            its first newline and at least MIN_TEXT bytes long, starts the
            pattern's literal or is started by it.  Strings that a module
            outside guest/test also contains (a driver's boot messages)
            are left out: no test selection controls them.

Prints "case_check: <case>: <test or line> <reason>" per problem and exits
1 when there is any.  O(test sources + case files).
"""
import collections
import pathlib
import re
import sys

MIN_TEXT = 10
TEST = re.compile(r"func\.func @(test_\w+)\(\)\s*->\s*i64\s*(?:attributes\s*\{([^}]*)\})?")
CASES = re.compile(r'test\.cases\s*=\s*"([^"]*)"')
FUNC = re.compile(r"^\s*func\.func (?:private )?@([\w.$]+)\(", re.M)
STRING = re.compile(r'llvm\.mlir\.global [^@\n]*constant @([\w.$]+)\("((?:[^"\\]|\\.)*)"\)')
ADDR = re.compile(r"llvm\.mlir\.addressof @([\w.$]+)")
CALL = re.compile(r"(?:func\.call|llvm\.call) @([\w.$]+)")
GREP = re.compile(r"grep((?:\s+-[A-Za-z]+)*)\s+'([^']+)'")
META = set(".[]()*+?{}|\\$")


def mlir_text(s):
    """The bytes of an MLIR string literal (\\XX hex escapes), decoded up
    to its first newline or NUL."""
    out = bytearray()
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 2 < len(s) + 1 and re.match(r"[0-9A-Fa-f]{2}", s[i + 1:i + 3]):
            out.append(int(s[i + 1:i + 3], 16))
            i += 3
        elif s[i] == "\\" and i + 1 < len(s):
            out.append(ord(s[i + 1]))
            i += 2
        else:
            out += s[i].encode()
            i += 1
    return out.split(b"\n")[0].split(b"\0")[0].decode("utf-8", "replace")


def literal(pattern, flags=""):
    """The literal text a grep pattern (with grep's option letters flags)
    requires at the start of a line ('' when it is not anchored there or
    starts with a metacharacter)."""
    if "F" in flags:
        return pattern if "x" in flags else ""
    if "x" in flags and not pattern.startswith("^"):
        pattern = "^" + pattern
    if not pattern.startswith("^"):
        return ""
    out = []
    i = 1
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern) and pattern[i + 1] in META:
            out.append(pattern[i + 1])
            i += 2
            continue
        if c in META:
            # A quantifier makes the previous character optional.
            if c in "*?{" and out:
                out.pop()
            break
        out.append(c)
        i += 1
    return "".join(out)


def test_cases(root="guest/test"):
    """test name -> its test.cases list (None for a generic test)."""
    out = {}
    for path in pathlib.Path(root).rglob("*.mlir"):
        for m in TEST.finditer(path.read_text(encoding="utf-8")):
            c = CASES.search(m.group(2) or "")
            out[m.group(1)] = c.group(1).split(",") if c else None
    return out


def printed_by(root="guest/test", other="guest"):
    """text -> the tests that print it (see the header)."""
    elsewhere = set()
    for path in pathlib.Path(other).rglob("*.mlir"):
        if pathlib.Path(root) in path.parents:
            continue
        for m in STRING.finditer(path.read_text(encoding="utf-8")):
            elsewhere.add(mlir_text(m.group(2)))
    texts = collections.defaultdict(set)
    for path in pathlib.Path(root).rglob("*.mlir"):
        src = path.read_text(encoding="utf-8")
        strings = {m.group(1): mlir_text(m.group(2)) for m in STRING.finditer(src)}
        starts = [(m.start(), m.group(1)) for m in FUNC.finditer(src)] + [(len(src), None)]
        uses, calls = {}, {}
        for (a, name), (b, _) in zip(starts, starts[1:]):
            body = src[a:b]
            uses[name] = {g for g in ADDR.findall(body) if g in strings}
            calls[name] = set(CALL.findall(body))
        for name in uses:
            if not name.startswith("test_"):
                continue
            seen, todo, globs = {name}, [name], set()
            while todo:
                f = todo.pop()
                globs |= uses.get(f, set())
                for c in calls.get(f, ()):
                    if c in uses and c not in seen:
                        seen.add(c)
                        todo.append(c)
            for g in globs:
                t = strings[g]
                if len(t) >= MIN_TEXT and t not in elsewhere:
                    texts[t].add(name)
    return texts


def problems(lines, tests, texts):
    """(case, subject, reason) for every rule a case breaks."""
    for line in lines:
        words = line.split()
        if len(words) < 3:
            continue
        case, suite, boot, required = words[0], words[1], words[2], words[3:]

        def selected(t):
            return case_runs(tests[t], suite, boot)

        for t in required:
            if t not in tests:
                yield case, t, "is not a test under guest/test"
            elif not selected(t):
                yield case, t, ("is required but not selected: "
                                + (f'its test.cases "{",".join(tests[t])}" lacks "{boot}"' if tests[t]
                                   else f'it is generic and {case} is suite=own; add test.cases naming "{boot}"'))
        path = pathlib.Path(f"tools/cases/{case}.sh")
        if not path.exists():
            continue
        for flags, pat in GREP.findall(path.read_text(encoding="utf-8")):
            lit = literal(pat, flags.replace("-", ""))
            if len(lit) < MIN_TEXT:
                continue
            printers = set()
            for text, ts in texts.items():
                if lit.startswith(text) or text.startswith(lit):
                    printers |= ts
            if printers and not any(selected(t) for t in printers):
                yield case, f"'{pat}'", ("is checked but printed only by " + ", ".join(sorted(printers))
                                         + f', none selected for "{boot}"')


def case_runs(cases, suite, boot):
    return boot in cases if cases else suite == "full"


def main():
    found = list(problems(sys.stdin, test_cases(), printed_by()))
    for case, subject, why in found:
        print(f"case_check: {case}: {subject} {why}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
