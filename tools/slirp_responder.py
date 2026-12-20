#!/usr/bin/env python3
"""Play QEMU's user-mode network for a guest on a socket netdev.

Runs tools/netpeer.py's Peer (ARP, DHCP, ICMP echo, DNS, SNTP and the ICMP
/ UDP echo probes toward the guest) over QEMU's UDP socket netdev: frames
from the guest arrive as datagrams on listen_port, frames to the guest go
to 127.0.0.1:guest_port.  Result lines start with "slirp_responder:".

usage: slirp_responder.py [listen_port] [guest_port]
env:   SLIRP_RESPONDER_SECONDS (default 600)
"""
import os
import select
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from netpeer import Peer


def port_arg(index, default):
    if len(sys.argv) <= index:
        return default
    arg = sys.argv[index]
    if arg in ("-h", "--help"):
        print(__doc__)
        raise SystemExit(0)
    try:
        port = int(arg)
    except ValueError:
        raise SystemExit("usage: slirp_responder.py [listen_port] [guest_port]") from None
    if not 1 <= port <= 65535:
        raise SystemExit("slirp_responder: ports are 1-65535")
    return port


def main():
    listen_port = port_arg(1, 1234)
    guest_port = port_arg(2, 1236)
    raw = os.environ.get("SLIRP_RESPONDER_SECONDS", "600")
    try:
        seconds = int(raw)
    except ValueError:
        raise SystemExit("slirp_responder: SLIRP_RESPONDER_SECONDS must be an integer") from None
    if seconds < 1:
        raise SystemExit("slirp_responder: SLIRP_RESPONDER_SECONDS must be positive")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", listen_port))
    ready(listen_port)
    guest = ("127.0.0.1", guest_port)
    peer = Peer(lambda frame: sock.sendto(frame, guest), "slirp_responder")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        readable, _, _ = select.select([sock], [], [], 0.1)
        if readable:
            frame, _ = sock.recvfrom(65536)
            peer.handle(frame)
        peer.probe(time.monotonic())
    print("slirp_responder: lifetime over", flush=True)


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    main()
