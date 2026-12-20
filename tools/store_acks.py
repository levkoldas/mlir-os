#!/usr/bin/env python3
"""Acknowledged-commit list for the store-crash verify case.

  store_acks.py init IMG        create an empty list (1 MiB raw disk image)
  store_acks.py merge LOG IMG   add the acknowledgements of a killed writer
                                boot's serial log to IMG

Log lines (guest/test/store/recovery_test.mlir, test_store_crash):
  ACK <id> <version>         a committed object version (the highest per
                             object is kept)
  SNAP <snap> <id> <version> a committed object snapshot of that version
  SNAPDROP <snap>            the deletion of a snapshot has started
  SNAPDEL <snap>             that deletion is committed

Image layout (read by the verifier boot): u64 count at byte 0, u64
snapshot count at byte 8, count {u64 id, u64 version} pairs from byte 16,
then the snapshot records {u64 snap, u64 id, u64 version, u64 state}:
state 0 must be readable as that version, 1 (deletion started, not
acknowledged) either that or gone, 2 gone.
Only complete lines count: the guest prints an acknowledgement after the
commit is durable, an intent before the operation starts, and the kill may
cut the last line.
"""
import re
import struct
import sys

SIZE = 1 << 20
LINE = re.compile(rb"^(ACK|SNAP|SNAPDROP|SNAPDEL)((?: \d+)+)\n", re.M)
ARGS = {b"ACK": 2, b"SNAP": 3, b"SNAPDROP": 1, b"SNAPDEL": 1}


def load(path):
    data = open(path, "rb").read()
    n, ns = struct.unpack_from("<QQ", data, 0)
    acks = {i: v for i, v in (struct.unpack_from("<QQ", data, 16 + 16 * k) for k in range(n))}
    base = 16 + 16 * n
    snaps = {}
    for k in range(ns):
        s, i, v, state = struct.unpack_from("<QQQQ", data, base + 32 * k)
        snaps[s] = [i, v, state]
    return acks, snaps


def save(path, acks, snaps):
    body = struct.pack("<QQ", len(acks), len(snaps))
    for i, v in sorted(acks.items()):
        body += struct.pack("<QQ", i, v)
    for s, (i, v, state) in sorted(snaps.items()):
        body += struct.pack("<QQQQ", s, i, v, state)
    if len(body) > SIZE:
        sys.exit(f"store_acks: {len(acks)} acks and {len(snaps)} snapshots do not fit {SIZE} bytes")
    open(path, "wb").write(body + bytes(SIZE - len(body)))


def merge(log, acks, snaps):
    new = 0
    for m in LINE.finditer(log):
        kind, args = m.group(1), [int(x) for x in m.group(2).split()]
        if len(args) != ARGS[kind]:
            sys.exit(f"store_acks: malformed line {m.group(0)!r}")
        a = args[0]
        if kind == b"ACK":
            v = args[1]
            if acks.get(a, -1) < v:
                acks[a] = v
                new += 1
        elif kind == b"SNAP":
            snaps[a] = [args[1], args[2], 0]
            new += 1
        elif a in snaps:
            state = 1 if kind == b"SNAPDROP" else 2
            if snaps[a][2] < state:
                snaps[a][2] = state
                new += 1
        else:
            sys.exit(f"store_acks: {kind.decode()} of unknown snapshot {a}")
    return new


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "init":
        save(sys.argv[2], {}, {})
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "merge":
        acks, snaps = load(sys.argv[3])
        new = merge(open(sys.argv[2], "rb").read(), acks, snaps)
        save(sys.argv[3], acks, snaps)
        kept = sum(1 for _, _, st in snaps.values() if st == 0)
        print(f"store_acks: {new} new acknowledgements, {len(acks)} objects, "
              f"{len(snaps)} snapshots ({kept} kept)")
        return 0 if new else 1
    sys.exit(__doc__)


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
