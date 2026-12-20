#!/usr/bin/env python3
"""Decode the Zstandard frames a test-image boot printed.

The guest emits `ZSTDENC:<name>:<level>:<srclen>:<sha256 hex>:<frame hex>` plus
`ZSTDENC-TIME:<name>:<level>:<srclen>:<ns>` (guest/test/lib/zstdenc_test).
Every zstd frame must decode with the host zstd CLI to srclen
bytes with the printed SHA-256; the text frames are compared with host
`zstd -<level>` (`--ultra` above 19) of the same bytes: guest level 3 may be
at most 10% larger than host level 3, and guest level 19 must be smaller
than guest level 3.  Usage: frame_verify.py BOOT_LOG

Each frame's host work (zstd decode, SHA-256, host compression at the same
level) is one task on a thread pool of one worker per host CPU: the zstd
subprocesses and hashlib run outside the GIL, so the 44 frames overlap and
the wall time is about the slowest frame (the --ultra -22 compressions)
instead of the sum.  Results print in sorted (name, level) order, identical
to a serial run.  Measured on the pgo case's 44-frame log on a 20-CPU host
(load ~110): serial 16.3 s, pool 4.0 s.
"""
import binascii
import hashlib
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

LEVELS = (1, 3, 9, 16, 19, 22)
EXPECTED = {name: LEVELS for name in
            ("text", "repetitive", "random", "chunk64k", "empty", "single", "onebyte")}
EXPECTED["multiblock"] = (3, 19)


def zstd_host(zstd, args, data):
    return subprocess.run([zstd, *args], input=data, capture_output=True, check=True).stdout


def check_frame(zstd, name, level, srclen, digest, frame):
    """Host decode of one guest frame, then host compression of its source."""
    out = zstd_host(zstd, ["-dc"], frame)
    if len(out) != srclen or hashlib.sha256(out).hexdigest() != digest:
        raise RuntimeError(f"zstd {name} L{level}: host decode does not match the source")
    return len(zstd_host(zstd, [f"-{level}", "-c"] + (["--ultra"] if level > 19 else []), out))


def main():
    log = open(sys.argv[1], "rb").read()
    zstd = shutil.which("zstd")
    if zstd is None:
        raise RuntimeError("host zstd CLI is required")
    frames = {}
    for m in re.finditer(rb"ZSTDENC:(\w+):(\d+):(\d+):([0-9a-f]{64}):([0-9a-f]+)\r?\n", log):
        name, level = m.group(1).decode(), int(m.group(2))
        frames[(name, level)] = (int(m.group(3)), m.group(4).decode(),
                                 binascii.unhexlify(m.group(5)))
    for name, levels in EXPECTED.items():
        for level in levels:
            if (name, level) not in frames:
                raise RuntimeError(f"no ZSTDENC line for {name} level {level}")
    keys = sorted(frames)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        hosts = pool.map(lambda key: check_frame(zstd, *key, *frames[key]), keys)
        for (name, level), host in zip(keys, hosts, strict=True):
            frame = frames[(name, level)][2]
            ratio = len(frame) / host
            print(f"frame-verify: zstd {name} L{level} guest={len(frame)} host={host} ratio={ratio:.3f}")
            if name == "text" and level == 3 and len(frame) > 1.10 * host:
                raise RuntimeError(f"guest level 3 text frame {len(frame)} > 110% of host {host}")
    if len(frames[("text", 19)][2]) >= len(frames[("text", 3)][2]):
        raise RuntimeError("guest level 19 text frame is not smaller than level 3")
    for m in re.finditer(rb"ZSTDENC-TIME:(\w+):(\d+):(\d+):(\d+)\r?\n", log):
        name, level, srclen, ns = m.group(1).decode(), int(m.group(2)), int(m.group(3)), int(m.group(4))
        print(f"frame-verify: zstd time {name} L{level} {srclen} bytes {ns / 1e6:.2f} ms "
              f"({srclen / max(ns, 1) * 1e3:.1f} MB/s)")
    print(f"frame-verify: {len(frames)} zstd frames decoded by the host")
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    try:
        sys.exit(main())
    except Exception as error:
        print(f"frame-verify: FAILED: {error}", file=sys.stderr)
        sys.exit(1)
