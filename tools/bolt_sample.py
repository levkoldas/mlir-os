#!/usr/bin/env python3
"""Perf-less sampling profile for BOLT (build.sh pgo).

  bolt_sample.py sample QMP_SOCKET SERIAL_LOG OUT
      Connects to QEMU's QMP socket and waits for the guest's first serial
      output. Until QEMU exits, reads each active vCPU's RIP with the HMP command
      `info registers -a` every INTERVAL (2 ms).  Writes OUT: one line
      "<hex address> <count>" per sampled address.  This is uniform
      time-based instruction-pointer sampling, the information `perf
      record` without LBR gives (BOLT's basic-sample / no_lbr mode), taken
      from outside the guest so neither PMU access nor guest support is
      needed.  O(samples).
  bolt_sample.py fdata ELF SAMPLES... -o OUT
      Keeps the samples that fall in ELF's executable PT_LOAD segments (one
      CPU-variant copy of a fat image) and writes them in BOLT's
      pre-aggregated basic-sample format ("E cycles", then "S <hex address>
      <count>"; llvm-bolt -p OUT --pa -ba).  OUT is empty when no sample hit
      this copy.  O(samples + segments).
"""
import argparse
import re
import struct
import sys
import time

INTERVAL = 0.002
RIP = re.compile(r'RIP=([0-9a-f]{16})\b[^\r\n]*\bHLT=0\b')


def sample(sock, log, out):
    sys.path.insert(0, __file__.rsplit('/', 1)[0])
    from qmp import Qmp, QmpError
    q = Qmp(sock, 60)
    with open(log, 'rb') as serial:
        while not q.closed() and not serial.read(1):
            time.sleep(INTERVAL)
    counts = {}
    taken = 0
    while not q.closed():
        try:
            text = q.call('human-monitor-command',
                          **{'command-line': 'info registers -a'})
        except QmpError as exc:
            if not q.closed() and not (isinstance(exc.__cause__, (BrokenPipeError, ConnectionResetError))
                                       and q.wait_closed(1)):
                raise
            break
        for m in RIP.finditer(text):
            a = int(m.group(1), 16)
            counts[a] = counts.get(a, 0) + 1
            taken += 1
        time.sleep(INTERVAL)
    with open(out, 'w') as f:
        for a in sorted(counts):
            f.write(f'{a:x} {counts[a]}\n')
    print(f'bolt_sample: {taken} samples, {len(counts)} addresses', file=sys.stderr)
    if not taken:
        sys.exit('bolt_sample: no samples')


def exec_ranges(path):
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] != b'\x7fELF':
        sys.exit(f'bolt_sample: {path}: not ELF')
    phoff, = struct.unpack_from('<Q', data, 0x20)
    phentsize, phnum = struct.unpack_from('<HH', data, 0x36)
    ranges = []
    for i in range(phnum):
        p_type, p_flags, _, vaddr, _, _, memsz, _ = struct.unpack_from(
            '<IIQQQQQQ', data, phoff + i * phentsize)
        if p_type == 1 and p_flags & 1:
            ranges.append((vaddr, vaddr + memsz))
    return ranges


def fdata(samples, elf, out):
    ranges = exec_ranges(elf)
    counts = {}
    for path in samples:
        with open(path) as f:
            for line in f:
                address, n = line.split()
                a = int(address, 16)
                if any(lo <= a < hi for lo, hi in ranges):
                    counts[a] = counts.get(a, 0) + int(n)
    with open(out, 'w') as f:
        if counts:
            f.write('E cycles\n')
            for a in sorted(counts):
                f.write(f'S {a:x} {counts[a]}\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('sock')
    s.add_argument('log')
    s.add_argument('out')
    d = sub.add_parser('fdata')
    d.add_argument('elf')
    d.add_argument('samples', nargs='+')
    d.add_argument('-o', dest='out', required=True)
    a = ap.parse_args()
    if a.cmd == 'sample':
        sample(a.sock, a.log, a.out)
    else:
        fdata(a.samples, a.elf, a.out)


if __name__ == '__main__':
    import lifeline
    lifeline.bind_to_parent()
    main()
