#!/usr/bin/env python3
"""Reads the PGO counters of an instrumented guest and rebuilds its profile.

    pgo_profile.py fetch QMP_SOCKET LOG OUT.cnts
    pgo_profile.py text CNTS... --elf ELF... -o OUT.proftext

fetch: the instrumented image's r0_prof_dump (r0-gen profdump) writes

    PRF SECTION <counter section address> <counters>     (hex)

on the console LOG and halts; fetch waits for that line, stops the machine
(QMP `stop`), copies the section out of guest memory (`pmemsave`: the
kernel image is identity-mapped, so the address is physical) and quits
QEMU.  OUT.cnts is "R0PRF1\0\0", the section address and the counter
count (two little-endian u64) and the raw counters.  tools/lib.sh boot
runs it for every boot when R0_PRF_DIR is set, so any verify case (and
several at once) can profile; the counters leave at memory speed.

text: ELF... are the candidate images (the CPU-variant copies of the fat
image); the one whose __llvm_prf_cnts section starts at a dump's address
is the copy that ran.  Its __llvm_prf_data records (NameRef, FuncHash,
CounterPtr relative to the record, ..., NumCounters; LLVM 23
INSTR_PROF_DATA, 72 bytes) and __llvm_prf_names (uncompressed: built with
-enable-name-compression=false) give every function's name, CFG hash and
counter slice; the counters of all dumps are summed per copy (boots of
different cases are one workload), and the output is llvm-profdata's text
format (":ir"), which `llvm-profdata merge` turns into an indexed profile.
A dump whose size does not match its header is rejected.  O(dumps x
counters + data).
"""
import argparse
import hashlib
import os
import re
import struct
import sys
import time

DATA = struct.Struct('<QQqqqqqI3HHI')
MAGIC = b'R0PRF1\0\0'
HEADER = struct.Struct('<8sQQ')
SECTION = re.compile(rb'^PRF SECTION ([0-9a-f]+) ([0-9a-f]+)\r?$', re.M)


def fail(msg):
    sys.exit(f'pgo_profile: {msg}')


def fetch(sock, log, out, timeout):
    """Wait for the PRF SECTION line in LOG, then copy the section via QMP."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from qmp import Qmp
    deadline = time.monotonic() + timeout
    m = None
    while m is None:
        with open(log, 'rb') as f:
            m = SECTION.search(f.read())
        if m is None:
            if time.monotonic() > deadline:
                fail(f'{log}: no PRF SECTION line within {timeout} s')
            time.sleep(0.05)
    addr, count = int(m.group(1), 16), int(m.group(2), 16)
    q = Qmp(sock, max(1, deadline - time.monotonic()))
    q.call('stop')
    raw = out + '.raw'
    q.call('pmemsave', val=addr, size=8 * count, filename=os.path.abspath(raw))
    data = open(raw, 'rb').read()
    os.unlink(raw)
    if len(data) != 8 * count:
        fail(f'pmemsave wrote {len(data)} bytes, want {8 * count}')
    with open(out, 'wb') as f:
        f.write(HEADER.pack(MAGIC, addr, count))
        f.write(data)
    q.call('quit')
    q.wait_closed(10)
    print(f'pgo_profile: {count} counters at {addr:#x} -> {out}', file=sys.stderr)


def read_cnts(path):
    data = open(path, 'rb').read()
    if len(data) < HEADER.size:
        fail(f'{path}: truncated')
    magic, addr, count = HEADER.unpack_from(data)
    if magic != MAGIC or len(data) != HEADER.size + 8 * count:
        fail(f'{path}: not a counter dump of {count} counters')
    return addr, list(struct.unpack_from(f'<{count}Q', data, HEADER.size))


def sections(path):
    data = open(path, 'rb').read()
    if data[:4] != b'\x7fELF':
        fail(f'{path}: not ELF')
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3a)
    hdrs = [struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize)
            for i in range(shnum)]
    strtab = hdrs[shstrndx]
    names = data[strtab[4]:strtab[4] + strtab[5]]
    out = {}
    for h in hdrs:
        name = names[h[0]:names.index(b'\0', h[0])].decode()
        out[name] = (h[3], data[h[4]:h[4] + h[5]] if h[1] != 8 else b'')
    return out


def uleb(b, pos):
    v = shift = 0
    while True:
        c = b[pos]
        pos += 1
        v |= (c & 0x7f) << shift
        shift += 7
        if not c & 0x80:
            return v, pos


def function_names(blob):
    names = {}
    pos = 0
    while pos < len(blob):
        if blob[pos] == 0:  # alignment padding between chunks
            pos += 1
            continue
        size, pos = uleb(blob, pos)
        zsize, pos = uleb(blob, pos)
        if zsize:
            fail('compressed __llvm_prf_names (build without '
                 '-enable-name-compression=false?)')
        for n in blob[pos:pos + size].split(b'\x01'):
            if n:
                ref = int.from_bytes(hashlib.md5(n).digest()[:8], 'little')
                names[ref] = n.decode()
        pos += size
    return names


def text(cnts, elfs, out):
    copies = {}  # section address -> (sections, summed counters)
    for path in cnts:
        base, counters = read_cnts(path)
        if base not in copies:
            secs = next((sec for sec in map(sections, elfs)
                         if '__llvm_prf_cnts' in sec and sec['__llvm_prf_cnts'][0] == base),
                        None)
            if secs is None:
                fail(f'{path}: no image among {elfs} has its counters at {base:#x}')
            copies[base] = (secs, [0] * len(counters))
        total = copies[base][1]
        if len(total) != len(counters):
            fail(f'{path}: {len(counters)} counters, other dumps of that copy {len(total)}')
        for i, v in enumerate(counters):
            total[i] += v
    funcs = 0
    with open(out, 'w') as f:
        f.write('# IR level Instrumentation Flag\n:ir\n')
        for base, (secs, counters) in sorted(copies.items()):
            data_addr, data = secs['__llvm_prf_data']
            names = function_names(secs['__llvm_prf_names'][1])
            if len(data) % DATA.size:
                fail(f'__llvm_prf_data size {len(data)} is not a multiple of {DATA.size}')
            for off in range(0, len(data), DATA.size):
                ref, fhash, cptr, _, _, _, _, ncnt, *_ = DATA.unpack_from(data, off)
                if ref not in names:
                    fail(f'name hash {ref:#x} not in __llvm_prf_names')
                start = (data_addr + off + cptr - base) // 8
                if start < 0 or start + ncnt > len(counters):
                    fail(f'{names[ref]}: counters out of range')
                f.write(f'{names[ref]}\n# Func Hash:\n{fhash}\n# Num Counters:\n{ncnt}\n'
                        '# Counter Values:\n')
                f.writelines(f'{v}\n' for v in counters[start:start + ncnt])
                f.write('\n')
                funcs += 1
            print(f'pgo_profile: copy at {base:#x}: {sum(1 for v in counters if v)} '
                  f'non-zero of {len(counters)} counters', file=sys.stderr)
    print(f'pgo_profile: {len(cnts)} dumps, {funcs} function records', file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch')
    f.add_argument('sock')
    f.add_argument('log')
    f.add_argument('out')
    f.add_argument('--timeout', type=float, default=60)
    t = sub.add_parser('text')
    t.add_argument('cnts', nargs='+')
    t.add_argument('--elf', dest='elfs', nargs='+', required=True)
    t.add_argument('-o', dest='out', required=True)
    a = ap.parse_args()
    if a.cmd == 'fetch':
        fetch(a.sock, a.log, a.out, a.timeout)
    else:
        text(a.cnts, a.elfs, a.out)


if __name__ == '__main__':
    main()
