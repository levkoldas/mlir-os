#!/usr/bin/env python3
"""Check the console lines of test_serial_stress (guest/test/io/serial_test).

Workers w = 0 .. n-1 print "sstress <w> <seq> <hex16> <x * (seq % 200)>" for
seq = 0 .. 299 and a timer prints "sstress irq <seq> <hex16>" for seq =
0 .. k - 1, hex16 = mix(w, seq) (timer: w = 255); the test ends with
"sstress done workers <n> lines 300 irq <k>" (k = 100 unless the timer
lines were late, which the test itself reports as a failure).  Every one
of those lines must appear intact, exactly once, and each writer's lines
in increasing seq order (the guest's console keeps program order across
CPUs).  Any other log line mentioning "sstress" means a damaged line.
With --panic (the boot ended in a panic right after the lines,
test_serial_panic) one line may also appear cut short right before its
whole copy: the panic flush writes the record a stopped UART writer had
begun again after a newline (io/serial.mlir, Panic).  Usage:
serial_stress_check.py [--panic] BOOT_LOG
"""
import re
import sys

M64 = (1 << 64) - 1
WORKER = re.compile(rb"^sstress (\d+) (\d+) ([0-9a-f]{16}) (x*)$")
IRQ = re.compile(rb"^sstress irq (\d+) ([0-9a-f]{16})$")
DONE = re.compile(rb"^sstress done workers (\d+) lines (\d+) irq (\d+)$")


def mix(w, seq):
    b = (w * 0x9E3779B97F4A7C15 + seq) & M64
    x = b ^ (b >> 31)
    return (x * 0xBF58476D1CE4E5B9) & M64


def main():
    args = sys.argv[1:]
    panic = args[:1] == ["--panic"]
    if panic:
        args = args[1:]
    lines = [raw.rstrip(b"\r") for raw in open(args[0], "rb").read().split(b"\n")]
    done = None
    seen = {}
    bad = []
    fragments = 0
    for i, line in enumerate(lines):
        if b"sstress" not in line:
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else b""
        if panic and fragments == 0 and len(nxt) > len(line) and nxt.startswith(line):
            fragments = 1
            continue
        m = WORKER.match(line)
        if m:
            w, seq = int(m.group(1)), int(m.group(2))
            ok = int(m.group(3), 16) == mix(w, seq) and len(m.group(4)) == seq % 200
            key = w
        else:
            m = IRQ.match(line)
            if m:
                seq = int(m.group(1))
                ok = int(m.group(2), 16) == mix(255, seq)
                key = "irq"
            else:
                m = DONE.match(line)
                if m and done is None:
                    done = tuple(int(g) for g in m.groups())
                    continue
                bad.append(line)
                continue
        if not ok:
            bad.append(line)
            continue
        seen.setdefault(key, []).append(seq)
    if done is None:
        print("serial_stress: no done line")
        return 1
    n, per, irqs = done
    want = {w: list(range(per)) for w in range(n)}
    want["irq"] = list(range(irqs))
    for key, seqs in want.items():
        got = seen.get(key, [])
        if got != seqs:
            missing = sorted(set(seqs) - set(got))[:5]
            print(f"serial_stress: writer {key}: {len(got)} lines, want {len(seqs)}; "
                  f"missing {missing}, in order {got == sorted(got)}")
            return 1
    if bad:
        print(f"serial_stress: {len(bad)} damaged lines, first {bad[0][:120]!r}")
        return 1
    print(f"serial_stress: ok {n} workers x {per} lines, {irqs} timer lines")
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
