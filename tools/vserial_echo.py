#!/usr/bin/env python3
"""Host end of a virtio-serial port backed by a QEMU socket chardev.

Connects to the chardev's UNIX socket (retrying until QEMU created it),
sends LINE and writes every byte the guest sends to OUT until QEMU closes
the socket.  Usage: vserial_echo.py SOCKET OUT [LINE]
"""
import socket
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready


def main():
    path, out = sys.argv[1], sys.argv[2]
    line = (sys.argv[3] if len(sys.argv) > 3 else "RING0 HOST INPUT") + "\n"
    ready(path)
    deadline = time.monotonic() + 30
    while True:
        try:
            s = socket.socket(socket.AF_UNIX)
            s.connect(path)
            break
        except OSError:
            if time.monotonic() > deadline:
                print(f"vserial: no chardev socket at {path}", file=sys.stderr)
                return 1
            time.sleep(0.1)
    s.sendall(line.encode())
    with open(out, "wb") as f:
        while True:
            data = s.recv(4096)
            if not data:
                break
            f.write(data)
            f.flush()
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
