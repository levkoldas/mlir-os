#!/usr/bin/env python3
"""Host-side symbolization of the guest's serial log (SPEC 22.4, 36.7).

Reads a serial log (a file or stdin) and the kernel image's ELF64 symbol
table, and resolves:

(a) panic reports of guest/core/idt.mlir: the "PANIC ... rip=<hex>" line,
    the "task <id> <sym>" line, every "  #<k> <address> <name>+0x<off>"
    frame of the "Call trace:" and the trace-ring records below it whose
    arguments are code addresses (irq: interrupted rip; exc: faulting rip;
    timer: callback; sample/stack: rip and return addresses).  Frames are
    printed as "  #<k> <address> <func>+0x<off>".  The guest already names
    frames from its in-image kallsyms table (core/ksyms.mlir, `r0-gen
    ksyms`); a guest name that disagrees with the ELF symbol table is
    reported and makes the exit status 1 (a stale ELF or a ksyms bug).
(b) stack samples of `trace dump` (core/trace.mlir trace kind sample):
    lines "sample cpu=<c> tsc=<t> <rip> <return address>..." in hex,
    innermost first.  They are aggregated into a flat profile (samples per
    function of the interrupted rip, i.e. self time, and per function
    anywhere on the stack, i.e. total time) and into folded stacks
    "outer;...;inner <count>" (the input format of Brendan Gregg's
    flamegraph.pl), both sorted by count, descending.

Symbols: every STT_FUNC and STT_NOTYPE symbol with a nonzero value in an
executable (SHF_EXECINSTR) section of .symtab, sorted by address; a symbol
covers the addresses up to the next one, the last up to __text_end (or the
end of its section) -- the coverage rule of the guest's kallsyms table, so
both name an address alike.  A fat image (build/fatelf.py) keeps only the
baseline copy's symbols; its CPU-variant copies are linked at their own
bases and kept next to it with symbols (ELF.x86-64, ELF.x86-64-v3, see
build.sh), so when those files exist they are read instead of ELF, each
covering its own address range, and addresses of whichever copy ran
resolve.  Return addresses of sampled stacks and of panic frames after #0
(the faulting rip) are looked up at address - 1 (the call instruction, as
perf and llvm-symbolizer do), so a call ending its function is not charged
to the next one; panic frames keep the guest's raw address and its offset
from the symbol found (the guest prints them that way, core/idt.mlir).
Parsing is O(n log n) for n
symbols (one sort); each lookup is a binary search, O(log n).

usage: symbolize.py --elf ELF [--folded] [LOG]
  --folded   print only the folded stacks (pipe into flamegraph.pl)
Exit status: 0, or 1 when a guest frame name disagrees with the ELF.
"""
import argparse
import bisect
import os
import re
import struct
import sys
from collections import Counter

SHT_SYMTAB = 2
SHF_EXECINSTR = 0x4
STT_NOTYPE = 0
STT_FUNC = 2


class Table:
    """Sorted text symbols of one ELF64 little-endian image."""

    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            raise ValueError(f"{path}: not an ELF64 little-endian file")
        (shoff,) = struct.unpack_from("<Q", data, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
        sections = []
        for i in range(shnum):
            (name, stype, flags, addr, off, size, link, info, align,
             entsize) = struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
            sections.append((stype, flags, addr, off, size, link, entsize))
        symtab = [s for s in sections if s[0] == SHT_SYMTAB]
        if not symtab:
            raise ValueError(f"{path}: no .symtab (stripped image?)")
        _, _, _, off, size, link, entsize = symtab[0]
        stroff = sections[link][3]
        found = {}
        text_end = None
        for i in range(size // entsize):
            st_name, st_info, _, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, off + i * entsize)
            end = data.index(b"\0", stroff + st_name)
            name = data[stroff + st_name:end].decode("utf-8", "replace")
            if name == "__text_end":
                text_end = st_value
            if (st_info & 0xF) not in (STT_FUNC, STT_NOTYPE) or not st_value or not name:
                continue
            if st_shndx == 0 or st_shndx >= len(sections) or not sections[st_shndx][1] & SHF_EXECINSTR:
                continue
            sec = sections[st_shndx]
            # One name per address: a function symbol wins over a label.
            if st_value not in found or (st_info & 0xF) == STT_FUNC:
                found[st_value] = (name, sec[2] + sec[4])
        if not found:
            raise ValueError(f"{path}: no text symbols")
        self.addrs = sorted(found)
        self.names = [found[a][0] for a in self.addrs]
        self.end = text_end if text_end is not None else max(e for _, e in found.values())


def image_files(elf):
    """The ELFs whose symbols describe image `elf`: its CPU-variant copies
    when they are kept next to it (a fat image), else elf itself."""
    variants = [elf + v for v in (".x86-64", ".x86-64-v3") if os.path.exists(elf + v)]
    return variants or [elf]


class Symbols:
    """Text symbols of one or more images with disjoint address ranges."""

    def __init__(self, paths):
        self.tables = [Table(p) for p in paths]

    def lookup(self, addr):
        """(name, offset) of the symbol covering addr, or None."""
        for t in self.tables:
            if t.addrs[0] <= addr < t.end:
                i = bisect.bisect_right(t.addrs, addr) - 1
                return t.names[i], addr - t.addrs[i]
        return None

    def fmt(self, addr):
        hit = self.lookup(addr)
        return "?" if hit is None else "{}+0x{:x}".format(*hit)

    def fmt_ret(self, addr):
        """fmt of return address addr: the symbol of the call (addr - 1),
        the offset of addr."""
        hit = self.lookup(addr - 1)
        return "?" if hit is None else f"{hit[0]}+0x{hit[1] + 1:x}"

    def func(self, addr):
        hit = self.lookup(addr)
        return f"[{addr:x}]" if hit is None else hit[0]


FRAME = re.compile(r"^  #(\d+) ([0-9a-f]{16}) (\S+)$")
PANIC = re.compile(r"^PANIC (.*) rip=([0-9a-f]{16})( .*)$")
RING = re.compile(r"^  (\d+) ([0-9a-f]{16}) ([a-z-]+) ([0-9a-f]{16}) ([0-9a-f]{16})(?: \S+)?$")
SAMPLE = re.compile(r"^sample cpu=(\d+) tsc=(\d+) ([0-9a-f]+(?: [0-9a-f]+)*)$")
# Ring kinds whose arguments are code addresses: (a is code, b is code).
CODE_ARGS = {"irq": (False, True), "exc": (False, True), "timer": (True, False),
             "sample": (True, False), "stack": (True, True)}


def panic_lines(lines, syms):
    """Symbolized panic report lines and the number of name mismatches."""
    out, bad, inside = [], 0, False
    for line in lines:
        m = PANIC.match(line)
        if m:
            inside = True
            out.append(f"PANIC {m.group(1)} rip={m.group(2)} {syms.fmt(int(m.group(2), 16))}")
            continue
        if not inside:
            continue
        if line == "---[ end panic ]---":
            out.append(line)
            inside = False
            continue
        m = FRAME.match(line)
        if m:
            addr = int(m.group(2), 16)
            # #0 is the faulting rip, the rest return addresses.
            mine = syms.fmt(addr) if m.group(1) == "0" else syms.fmt_ret(addr)
            note = ""
            if m.group(3) != mine:
                bad += 1
                note = f"   MISMATCH: guest says {m.group(3)}"
            out.append(f"  #{m.group(1)} {m.group(2)} {mine}{note}")
            continue
        m = RING.match(line)
        if m:
            ca, cb = CODE_ARGS.get(m.group(3), (False, False))
            a, b = int(m.group(4), 16), int(m.group(5), 16)
            names = [syms.fmt(v) for v, code in ((a, ca), (b, cb)) if code and v]
            out.append("  " + " ".join(line.split()[:5]) + ("  " + " ".join(names) if names else ""))
            continue
        # The task line (the guest names the task's entry function; its
        # address is not printed), the section headers.
        if line.startswith((" task ", "Call trace:", "trace cpu ")):
            out.append(line)
    return out, bad


def profile(lines, syms):
    """(samples, self Counter, total Counter, folded Counter)."""
    self_c, total_c, folded = Counter(), Counter(), Counter()
    n = 0
    for line in lines:
        m = SAMPLE.match(line)
        if not m:
            continue
        addrs = [int(x, 16) for x in m.group(3).split()]
        # Innermost first: the rip, then return addresses (looked up at the call).
        funcs = [syms.func(addrs[0])] + [syms.func(a - 1) for a in addrs[1:]]
        n += 1
        self_c[funcs[0]] += 1
        for f in set(funcs):
            total_c[f] += 1
        folded[";".join(reversed(funcs))] += 1
    return n, self_c, total_c, folded


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--elf", required=True, help="kernel image (build/out/os.elf or build/out/test/os.elf)")
    ap.add_argument("--folded", action="store_true", help="print only the folded stacks")
    ap.add_argument("log", nargs="?", help="serial log (default: stdin)")
    args = ap.parse_args()
    files = image_files(args.elf)
    syms = Symbols(files)
    src = open(args.log, "rb") if args.log else sys.stdin.buffer
    with src:
        lines = [raw.decode("utf-8", "replace").rstrip("\r\n") for raw in src]
    n, self_c, total_c, folded = profile(lines, syms)
    if args.folded:
        for stack, c in folded.most_common():
            print("%s %d" % (stack, c))
        return 0
    report, bad = panic_lines(lines, syms)
    for line in report:
        print(line)
    if n:
        print("profile: %d samples" % n)
        print("  %7s %6s %7s %6s  %s" % ("self", "%", "total", "%", "function"))
        for f, c in sorted(total_c.items(), key=lambda kv: (-self_c[kv[0]], -kv[1], kv[0])):
            print("  %7d %5.1f%% %7d %5.1f%%  %s" % (self_c[f], 100.0 * self_c[f] / n, c, 100.0 * c / n, f))
        print("folded stacks:")
        for stack, c in folded.most_common():
            print("  %s %d" % (stack, c))
    if bad:
        print("symbolize: %d guest frame name(s) disagree with %s" % (bad, " ".join(files)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
