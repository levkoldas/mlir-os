#!/usr/bin/env python3
"""Verify the virtio-pmem backing file holds what test_pmem_region and
test_pmem_persist_par made durable: the u64 "RING0PME" at offset 0, bytes
i & 0xff in the page at offset 4096 and bytes (j * 7 + 3) & 0xff at every
offset j of [64 KiB, 2 MiB) (written back by pmem_writeback's striped parallel
path)."""
import pathlib
import sys

WANT = b"EMP0GNIR"  # little-endian bytes of the guest's u64 "RING0PME"
PAGE = bytes(i & 0xFF for i in range(4096))
PAR_LO, PAR_HI = 65536, 2097152
PAR = bytes((j * 7 + 3) & 0xFF for j in range(PAR_LO, PAR_HI))


def main():
    path = pathlib.Path(sys.argv[1])
    try:
        data = path.read_bytes()
    except OSError as exc:
        print(f"pmem-verify: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    if data[:8] != WANT:
        print(f"pmem-verify: FAIL magic {data[:8].hex()} != {WANT.hex()}", file=sys.stderr)
        return 1
    if data[4096:8192] != PAGE:
        print("pmem-verify: FAIL page at 4096 differs", file=sys.stderr)
        return 1
    if data[PAR_LO:PAR_HI] != PAR:
        print("pmem-verify: FAIL parallel-persist range differs", file=sys.stderr)
        return 1
    print(f"pmem-verify: {path} magic, page and parallel-persist range ok")
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
