#!/usr/bin/env python3
"""Merges per-CPU-variant kernel ELFs into one PVH-bootable fat ELF.

    fatelf.py PRIMARY.elf OTHER.elf... -o OUT.elf

PRIMARY (the x86-64 baseline copy, linked at 2 MiB) keeps everything: ELF
header, entry, PT_NOTE (the Xen PVH note), section headers and symbols.
Every PT_LOAD segment of each OTHER copy (linked at its own base, see
build.sh V3_BASE) is appended to the file and described by an extra
program header; its sections and symbols are dropped (each variant ELF is
kept next to OUT with symbols).  The loader (QEMU's PVH ELF loader) loads
every PT_LOAD by its physical address and zero-fills p_memsz beyond
p_filesz, so each copy is loaded exactly as linked.  The baseline's boot
entry jumps to the other copy's entry when the CPU has its features
(ring0-lower-native, r0_variant_v3_entry).  Fails when two copies' load
ranges overlap.  O(file size).
"""
import argparse
import struct
import sys

EH = struct.Struct('<16sHHIQQQIHHHHHH')
PH = struct.Struct('<IIQQQQQQ')
PT_LOAD = 1
PAGE = 0x1000


def read_elf(path):
    data = open(path, 'rb').read()
    if data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
        sys.exit(f'fatelf: {path}: not a little-endian ELF64 file')
    eh = EH.unpack_from(data, 0)
    phoff, phentsize, phnum = eh[5], eh[9], eh[10]
    phdrs = [list(PH.unpack_from(data, phoff + i * phentsize)) for i in range(phnum)]
    return data, eh, phdrs


def load_ranges(phdrs):
    return [(p[4], p[4] + p[6]) for p in phdrs if p[0] == PT_LOAD and p[6]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('primary')
    ap.add_argument('others', nargs='+')
    ap.add_argument('-o', dest='out', required=True)
    a = ap.parse_args()

    data, eh, phdrs = read_elf(a.primary)
    out = bytearray(data)
    ranges = [(lo, hi, a.primary) for lo, hi in load_ranges(phdrs)]
    new_phdrs = [list(p) for p in phdrs]
    for path in a.others:
        odata, _, ophdrs = read_elf(path)
        for lo, hi in load_ranges(ophdrs):
            for plo, phi, pfile in ranges:
                if lo < phi and plo < hi:
                    sys.exit(f'fatelf: {path} [{lo:#x},{hi:#x}) overlaps '
                             f'{pfile} [{plo:#x},{phi:#x})')
            ranges.append((lo, hi, path))
        # Elf64_Phdr: type, flags, offset, vaddr, paddr, filesz, memsz, align
        for p in ophdrs:
            if p[0] != PT_LOAD:
                continue
            off = p[2]
            # Keep the file offset congruent to the address modulo the
            # alignment, as the ELF specification requires for PT_LOAD.
            align = max(p[7], PAGE)
            pad = (p[3] - len(out)) % align
            out += b'\0' * pad
            new = list(p)
            new[2] = len(out)
            out += odata[off:off + p[5]]
            new_phdrs.append(new)
    # The program header table goes at the end of the file.
    out += b'\0' * ((-len(out)) % 8)
    phoff = len(out)
    for p in new_phdrs:
        out += PH.pack(*p)
    eh = list(eh)
    eh[5] = phoff
    eh[10] = len(new_phdrs)
    out[0:EH.size] = EH.pack(*eh)
    with open(a.out, 'wb') as f:
        f.write(out)


if __name__ == '__main__':
    main()
