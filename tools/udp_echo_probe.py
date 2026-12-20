#!/usr/bin/env python3
"""Probe the guest's UDP echo service (RFC 862) through a QEMU hostfwd rule.

Sends datagrams of 1, 56, 512 and 1400 bytes to HOST:PORT, each repeated
every 0.5 s until it comes back unchanged, then "R0-END", repeated every
0.5 s until the guest acknowledges it with "R0-END-ACK", to end the guest's
service.  With --family 6 the probe runs over IPv6; HOST may then be a
link-scope multicast group with its interface ("ff02::1%tap0", the
all-nodes group of the netns cases): the first echo's source becomes the
unicast destination of every later datagram, so the guest's address need
not be known in advance.  Prints "udp_echo_probe: ok" and exits 0, or
exits 1 after SECONDS (default 240).  probe(host, port, deadline, family)
is the same as a library call (tools/hostpeer.py with_echo_probe);
deadline is a time.monotonic() value.

usage: udp_echo_probe.py [--family 4|6] HOST PORT [SECONDS]
"""
import argparse
import socket
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready


def payload(size):
    return bytes((i * 31 + size) & 255 for i in range(size))


def probe(host, port, deadline, family=4, cancel=None):
    af = socket.AF_INET6 if family == 6 else socket.AF_INET
    dest = socket.getaddrinfo(host, port, af, socket.SOCK_DGRAM)[0][4]
    group = family == 6 and dest[0].lower().startswith("ff")
    sock = socket.socket(af, socket.SOCK_DGRAM)
    sock.settimeout(0.5)
    with sock:
        for size in (1, 56, 512, 1400):
            data = payload(size)
            while True:
                if cancel is not None and cancel.is_set():
                    return False
                if time.monotonic() >= deadline:
                    print("udp_echo_probe: timeout waiting for %d-byte echo" % size, flush=True)
                    return False
                sock.sendto(data, dest)
                try:
                    got, peer = sock.recvfrom(4096)
                except (TimeoutError, ConnectionRefusedError):
                    continue
                if got == data:
                    if group:
                        dest, group = peer, False
                        print(f"udp_echo_probe: guest answers from {peer[0]}", flush=True)
                    break
        while True:
            if cancel is not None and cancel.is_set():
                return False
            if time.monotonic() >= deadline:
                print("udp_echo_probe: timeout waiting for R0-END-ACK", flush=True)
                return False
            sock.sendto(b"R0-END", dest)
            try:
                got, _ = sock.recvfrom(4096)
            except (TimeoutError, ConnectionRefusedError):
                continue
            if got == b"R0-END-ACK":
                break
    print("udp_echo_probe: ok", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--family", type=int, choices=(4, 6), default=4)
    ap.add_argument("host")
    ap.add_argument("port", type=int)
    ap.add_argument("seconds", type=int, nargs="?", default=240)
    a = ap.parse_args()
    ready(a.port)
    sys.exit(0 if probe(a.host, a.port, time.monotonic() + a.seconds, a.family) else 1)


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    main()
