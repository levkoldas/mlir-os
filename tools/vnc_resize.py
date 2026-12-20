#!/usr/bin/env python3
"""Ask QEMU's VNC server for a new desktop size (RFB ExtendedDesktopSize).

The guest prints "DISPLAY RESIZE WxH" when it waits for a display change
(test_render_resize).  The helper then connects to QEMU's VNC server on a
unix socket as an RFB 3.8 client (security type None, shared ClientInit),
announces the encodings Raw, DesktopSize (-223) and ExtendedDesktopSize
(-308), and sends SetDesktopSize (message 251) for one screen of W x H.

QEMU (ui/vnc.c) forwards the request as the console's UI info
(qemu_console_set_ui_info, no delay) and answers with an
ExtendedDesktopSize rectangle of reason 1 (client request) and status 4
("request forwarded"); status 3 means the console cannot take UI info.
virtio-gpu (hw/display/virtio-gpu-base.c virtio_gpu_ui_info) stores W x H
as scanout 0's preferred mode and raises VIRTIO_GPU_EVENT_DISPLAY.  Once
the guest shows a W x H resource on scanout 0, QEMU's display surface
changes and the server announces it (ExtendedDesktopSize, reason 0).

The helper succeeds when the request was forwarded and the server then
announced a W x H desktop; it fails when the guest prints its verdict
("TESTS ...") or QEMU closes the connection first.  The client never sends
FramebufferUpdateRequest, so the server sends no pixel data.

Usage: vnc_resize.py VNC_SOCKET BOOT_LOG
"""
import os
import re
import select
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready

VERDICT = re.compile(rb"^TESTS (PASSED|FAILED)", re.M)
MARKER = re.compile(rb"^DISPLAY RESIZE (\d+)x(\d+)$", re.M)
ENC_RAW = 0
ENC_DESKTOP_SIZE = -223
ENC_EXT_DESKTOP_SIZE = -308
LIMIT = 200


class Fail(Exception):
    pass


def recv_exact(s, n, deadline):
    buf = b""
    while len(buf) < n:
        s.settimeout(max(0.1, deadline - time.monotonic()))
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise Fail("server closed the connection during the handshake")
        buf += chunk
    return buf


def handshake(s, deadline):
    """RFB 3.8 with security None and a shared session; the desktop size."""
    version = recv_exact(s, 12, deadline)
    if not version.startswith(b"RFB 003."):
        raise Fail(f"not an RFB server: {version!r}")
    s.sendall(b"RFB 003.008\n")
    (n,) = recv_exact(s, 1, deadline)
    if n == 0:
        (rlen,) = struct.unpack(">I", recv_exact(s, 4, deadline))
        raise Fail(f"server refused: {recv_exact(s, rlen, deadline)!r}")
    types = recv_exact(s, n, deadline)
    if 1 not in types:
        raise Fail(f"security type None not offered: {list(types)}")
    s.sendall(b"\x01")
    (result,) = struct.unpack(">I", recv_exact(s, 4, deadline))
    if result != 0:
        raise Fail(f"security result {result}")
    s.sendall(b"\x01")  # ClientInit: shared
    w, h = struct.unpack(">HH", recv_exact(s, 4, deadline))
    recv_exact(s, 16, deadline)  # pixel format
    (nlen,) = struct.unpack(">I", recv_exact(s, 4, deadline))
    recv_exact(s, nlen, deadline)
    return w, h


def set_encodings(s, encodings):
    s.sendall(struct.pack(">BxH", 2, len(encodings))
              + b"".join(struct.pack(">i", e) for e in encodings))


def set_desktop_size(s, w, h):
    # Message 251: padding, width, height, screen count, padding, then one
    # screen {u32 id, u16 x, u16 y, u16 width, u16 height, u32 flags}.
    s.sendall(struct.pack(">BxHHBx", 251, w, h, 1)
              + struct.pack(">IHHHHI", 0, 0, 0, w, h, 0))


def parse(buf):
    """One server message from buf: (bytes used, [(reason, status, w, h)])
    for every ExtendedDesktopSize / DesktopSize rectangle, or None when buf
    holds only part of it."""
    if not buf:
        return None
    kind = buf[0]
    if kind == 0:  # FramebufferUpdate
        if len(buf) < 4:
            return None
        (n,) = struct.unpack_from(">H", buf, 2)
        pos, events = 4, []
        for _ in range(n):
            if len(buf) < pos + 12:
                return None
            x, y, w, h, enc = struct.unpack_from(">HHHHi", buf, pos)
            pos += 12
            if enc == ENC_EXT_DESKTOP_SIZE:
                if len(buf) < pos + 4:
                    return None
                screens = buf[pos]
                pos += 4 + 16 * screens
                if len(buf) < pos:
                    return None
                events.append((x, y, w, h))
            elif enc == ENC_DESKTOP_SIZE:
                events.append((0, 0, w, h))
            else:
                raise Fail(f"unrequested rectangle encoding {enc}")
        return pos, events
    if kind == 2:  # Bell
        return 1, []
    if kind == 3:  # ServerCutText
        if len(buf) < 8:
            return None
        (n,) = struct.unpack_from(">I", buf, 4)
        return (8 + n, []) if len(buf) >= 8 + n else None
    raise Fail(f"unexpected server message type {kind}")


def wait_marker(log, deadline):
    while True:
        text = open(log, "rb").read()
        m = MARKER.search(text)
        if m:
            return int(m.group(1)), int(m.group(2))
        if VERDICT.search(text):
            raise Fail("the guest never asked for a display resize")
        if time.monotonic() > deadline:
            raise Fail("timed out waiting for the resize request")
        time.sleep(0.1)


def run(sock_path, log):
    start = time.monotonic()
    w, h = wait_marker(log, start + LIMIT)
    s = socket.socket(socket.AF_UNIX)
    s.connect(sock_path)
    cw, ch = handshake(s, time.monotonic() + 10)
    print(f"vnc: connected, desktop {cw}x{ch}", flush=True)
    set_encodings(s, [ENC_RAW, ENC_EXT_DESKTOP_SIZE, ENC_DESKTOP_SIZE])
    set_desktop_size(s, w, h)
    print(f"vnc: SetDesktopSize {w}x{h} sent", flush=True)
    forwarded = False
    buf = b""
    s.setblocking(False)
    while True:
        if time.monotonic() > start + LIMIT:
            raise Fail("timed out waiting for the new desktop size")
        r, _, _ = select.select([s], [], [], 0.2)
        if r:
            chunk = s.recv(65536)
            if not chunk:
                raise Fail("server closed the connection")
            buf += chunk
        while True:
            got = parse(buf)
            if got is None:
                break
            used, events = got
            buf = buf[used:]
            for reason, status, ew, eh in events:
                if reason == 1:
                    if status not in (0, 4):
                        raise Fail(f"SetDesktopSize refused, status {status}")
                    forwarded = True
                    print(f"vnc: SetDesktopSize forwarded (status {status})", flush=True)
                else:
                    print(f"vnc: desktop {ew}x{eh}", flush=True)
                    if forwarded and (ew, eh) == (w, h):
                        return
        if VERDICT.search(open(log, "rb").read()):
            raise Fail("the guest finished before the desktop became "
                       f"{w}x{h}" + ("" if forwarded else " (request not forwarded)"))


def main():
    sock_path, log = sys.argv[1:3]
    ready()
    try:
        run(sock_path, log)
    except (Fail, OSError) as e:
        print(f"vnc: {e}")
        return 1
    print("vnc: resize ok")
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
