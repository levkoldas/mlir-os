"""Shared pieces of the verify cases' host peers (library).

Design: the peers (tcp_peer, quic_peer, quic_cases, h3_peer) all speak the
same line protocol with the guest over a TCP control connection and all
run the UDP echo prober beside their own work; this module holds that
common part once.  Deadlines are absolute time.monotonic() values.

  listen(host, port, kind="tcp", backlog=4) -> socket
      bound (SO_REUSEADDR) and, for TCP, listening; port 0 picks a free
      one; an IPv6 host (it contains ':') gives an AF_INET6 socket
  readline(conn, deadline) -> str      one "\\n"-terminated line, stripped;
      RuntimeError when the peer closes first, TimeoutError once the
      deadline passed and nothing more has arrived.  Peeks (MSG_PEEK) at what arrived and receives up
      to the newline only, so nothing past the line is consumed: O(line
      length) bytes copied, one recv pair per arrival instead of one recv
      per byte.
  recv_exact(conn, n, deadline) -> bytes   TimeoutError as readline
  with_echo_probe(host, port, deadline, family=4) -> context manager
      running udp_echo_probe.probe in a thread; its `.ok` is set when the
      block exits (the exit waits for the probe until the deadline)
  ready(*ports)                        prints "READY <ports>" on stdout: the
      peer listens on everything the guest and QEMU will reach (the verify
      driver's lib.sh:wait_ready waits for this line)
  done(ctrl, ok, reason="")            sends "DONE ok" or "DONE fail
      <reason>" on the control connection

Command line (the verify driver's port allocation, tools/verify.sh):
  hostpeer.py ports REGISTRY KIND:NAME...   prints "NAME=VALUE" per spec:
      a free 127.0.0.1 TCP or UDP port below the ephemeral range (kind
      tcp/udp; both: free for TCP and UDP, e.g. a DNS server), a vsock
      port (vsock) or an unused vsock guest CID (cid).  REGISTRY lists every
      value handed out during the verify run, so concurrent cases never
      share one (allocate()).
"""
import contextlib
import errno
import socket
import threading
import time


def listen(host, port, kind="tcp", backlog=4):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    s = socket.socket(family, socket.SOCK_STREAM if kind == "tcp" else socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    if kind == "tcp":
        s.listen(backlog)
    return s


def _recv(conn, n, deadline, flags=0):
    """recv within the deadline; past it only what already arrived (a 1 ms
    wait), else TimeoutError."""
    conn.settimeout(max(deadline - time.monotonic(), 0.001))
    return conn.recv(n, flags)


def readline(conn, deadline, *, limit=None):
    buf = bytearray()
    while True:
        peek = _recv(conn, 4096, deadline, socket.MSG_PEEK)
        if not peek:
            raise RuntimeError(f"control connection closed (got {bytes(buf)!r})")
        nl = peek.find(b"\n")
        take = len(peek) if nl < 0 else nl + 1
        if limit is not None and len(buf) + take > limit:
            raise RuntimeError(f"control line exceeds {limit} bytes")
        buf += conn.recv(take)
        if nl >= 0:
            return buf.decode().strip()


def recv_exact(conn, n, deadline):
    buf = bytearray()
    while len(buf) < n:
        b = _recv(conn, n - len(buf), deadline)
        if not b:
            raise RuntimeError(f"connection closed after {len(buf)} of {n} bytes")
        buf += b
    return bytes(buf)


class _Probe:
    def __init__(self, host, port, deadline, family):
        self.ok = False
        self.cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(host, port, deadline, family),
                                        daemon=True)
        self._deadline = deadline
        self._thread.start()

    def _run(self, host, port, deadline, family):
        # udp_echo_probe imports this module for ready(): import it here.
        import udp_echo_probe
        self.ok = udp_echo_probe.probe(host, port, deadline, family, self.cancel)

    def join(self):
        self._thread.join(max(0.0, self._deadline - time.monotonic()) + 5)


@contextlib.contextmanager
def with_echo_probe(host, port, deadline, family=4):
    p = _Probe(host, port, deadline, family)
    try:
        yield p
    finally:
        p.join()


def ready(*ports):
    print(" ".join(["READY"] + [str(p) for p in ports]), flush=True)


def done(ctrl, ok, reason=""):
    msg = "DONE ok\n" if ok else (f"DONE fail {reason}\n" if reason else "DONE fail\n")
    ctrl.sendall(msg.encode())

def _vsock_cid_free(cid):
    """True when no running VM uses guest CID `cid` (VHOST_VSOCK_SET_GUEST_CID
    on a fresh /dev/vhost-vsock owner fails with EADDRINUSE otherwise)."""
    import fcntl
    import os
    import struct
    vhost_set_owner = 0xAF01
    vhost_vsock_set_guest_cid = 0x4008AF60
    fd = os.open("/dev/vhost-vsock", os.O_RDWR)
    try:
        fcntl.ioctl(fd, vhost_set_owner)
        fcntl.ioctl(fd, vhost_vsock_set_guest_cid, struct.pack("Q", cid))
        return True
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            return False
        raise
    finally:
        os.close(fd)


def _ephemeral_range():
    """The kernel's ephemeral port range (ip_local_port_range)."""
    with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
        lo, hi = f.read().split()
    return int(lo), int(hi)


def allocate(specs, registry):
    """name -> value for every "kind:name" in specs (kind tcp, udp, both = a
    port free for TCP and UDP alike, vsock or cid).  TCP/UDP ports are drawn at random from 10000 up to the start of
    the kernel's ephemeral range, so no other process's outgoing socket can
    take one between allocation and use, and must bind on 127.0.0.1; vsock
    ports come from the kernel (bind to any port), CIDs must be unused.
    All sockets of one call stay open until every value is chosen, so a
    call never hands one out twice.  Under an exclusive lock on `registry`
    (a file listing every value handed out by earlier calls of this verify
    run) a listed value is rejected and drawn again, so concurrent cases
    never share one either.  Expected O(len(specs)) draws."""
    import fcntl
    import random
    held, out = [], {}
    eph_lo, _ = _ephemeral_range()
    with open(registry, "a+") as reg:
        fcntl.flock(reg, fcntl.LOCK_EX)
        reg.seek(0)
        used = set(reg.read().split())
        for spec in specs:
            kind, name = spec.split(":", 1)
            while True:
                if kind == "cid":
                    value = random.randrange(3, 1 << 20)
                    if str(value) in used or not _vsock_cid_free(value):
                        continue
                elif kind == "vsock":
                    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
                    s.bind((socket.VMADDR_CID_ANY, socket.VMADDR_PORT_ANY))
                    held.append(s)
                    value = s.getsockname()[1]
                    if str(value) in used:
                        continue
                else:
                    value = random.randrange(10000, eph_lo)
                    if str(value) in used:
                        continue
                    types = {"udp": (socket.SOCK_DGRAM,), "tcp": (socket.SOCK_STREAM,),
                             "both": (socket.SOCK_DGRAM, socket.SOCK_STREAM)}[kind]
                    bound = []
                    try:
                        for t in types:
                            s = socket.socket(socket.AF_INET, t)
                            bound.append(s)
                            s.bind(("127.0.0.1", value))
                    except OSError as e:
                        for s in bound:
                            s.close()
                        if e.errno == errno.EADDRINUSE:
                            continue
                        raise
                    held.extend(bound)
                break
            used.add(str(value))
            out[name] = value
            reg.write("%d\n" % value)
        reg.flush()
    for s in held:
        s.close()
    return out


def main(argv):
    if len(argv) < 3 or argv[0] != "ports":
        raise SystemExit("usage: hostpeer.py ports REGISTRY KIND:NAME...")
    for name, value in allocate(argv[2:], argv[1]).items():
        print("%s=%d" % (name, value))


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    import sys
    main(sys.argv[1:])
