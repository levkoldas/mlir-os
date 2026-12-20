#!/usr/bin/env python3
"""WebSocket echo check against the guest's httpd (RFC 6455).

Usage: ws_echo_client.py HOST PORT [SECONDS]

Connects to ws://HOST:PORT/ws (retrying the TCP connect every 0.5 s until
SECONDS, default 120, have passed), performs the opening handshake and
checks Sec-WebSocket-Accept, then sends masked text and binary messages of
0, 1, 125, 126, 65535, 65536 and 200000 bytes, one text message fragmented
into three frames and a ping, checking every echo (and the pong), and ends
with close 1000, expecting the close echo.  Prints "ws_echo_client: ok" and
exits 0, or prints the failure and exits 1.  Standard library only.
"""

import base64
import hashlib
import os
import socket
import struct
import sys
import time

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
SIZES = [0, 1, 125, 126, 65535, 65536, 200000]
IO_TIMEOUT = 30.0


class Failure(Exception):
    pass


def connect(host, port, seconds):
    deadline = time.monotonic() + seconds
    while True:
        try:
            return socket.create_connection((host, port), timeout=IO_TIMEOUT)
        except OSError as e:
            if time.monotonic() + 0.5 > deadline:
                raise Failure(f"connect to {host}:{port} failed: {e}") from e
            time.sleep(0.5)


class Conn:
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""

    def fill(self):
        data = self.sock.recv(65536)
        if not data:
            raise Failure("connection closed by the server")
        self.buf += data

    def take(self, n):
        while len(self.buf) < n:
            self.fill()
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def handshake(self, host, port):
        key = base64.b64encode(os.urandom(16))
        req = (b"GET /ws HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\n"
               b"Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
               b"Sec-WebSocket-Version: 13\r\n\r\n" % (host.encode(), port, key))
        self.sock.sendall(req)
        while b"\r\n\r\n" not in self.buf:
            if len(self.buf) > 65536:
                raise Failure("handshake response head too long")
            self.fill()
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        lines = head.split(b"\r\n")
        status = lines[0].split(b" ")
        if len(status) < 2 or status[1] != b"101":
            raise Failure(f"handshake status line {lines[0]!r}")
        fields = {}
        for line in lines[1:]:
            name, _, value = line.partition(b":")
            fields[name.strip().lower()] = value.strip()
        want = base64.b64encode(hashlib.sha1(key + GUID).digest())
        if fields.get(b"sec-websocket-accept") != want:
            raise Failure("Sec-WebSocket-Accept {!r}, expected {!r}".format(fields.get(b"sec-websocket-accept"), want))
        if fields.get(b"upgrade", b"").lower() != b"websocket":
            raise Failure("Upgrade field {!r}".format(fields.get(b"upgrade")))

    def send_frame(self, fin, opcode, payload):
        b0 = (0x80 if fin else 0) | opcode
        n = len(payload)
        if n < 126:
            head = struct.pack("!BB", b0, 0x80 | n)
        elif n < 65536:
            head = struct.pack("!BBH", b0, 0x80 | 126, n)
        else:
            head = struct.pack("!BBQ", b0, 0x80 | 127, n)
        mask = os.urandom(4)
        k = (mask * ((n + 3) // 4 + 1))[:n]
        masked = (int.from_bytes(payload, "big") ^ int.from_bytes(k, "big")).to_bytes(n, "big") if n else b""
        self.sock.sendall(head + mask + masked)

    def recv_frame(self):
        b0, b1 = self.take(2)
        if b1 & 0x80:
            raise Failure("server frame is masked")
        if b0 & 0x70:
            raise Failure("server frame has RSV bits set")
        n = b1 & 0x7F
        if n == 126:
            (n,) = struct.unpack("!H", self.take(2))
        elif n == 127:
            (n,) = struct.unpack("!Q", self.take(8))
        return bool(b0 & 0x80), b0 & 0x0F, self.take(n)

    def expect(self, what, opcode, payload):
        fin, op, data = self.recv_frame()
        if not fin:
            raise Failure(f"{what}: echo frame without FIN")
        if op != opcode:
            raise Failure("%s: opcode %d, expected %d" % (what, op, opcode))
        if data != payload:
            raise Failure("%s: payload of %d bytes differs (expected %d)"
                          % (what, len(data), len(payload)))


def run(host, port, seconds):
    sock = connect(host, port, seconds)
    try:
        c = Conn(sock)
        c.handshake(host, port)
        for n in SIZES:
            text = bytes(0x20 + (i * 7) % 95 for i in range(n))
            c.send_frame(True, 1, text)
            c.expect("text %d" % n, 1, text)
            data = os.urandom(n)
            c.send_frame(True, 2, data)
            c.expect("binary %d" % n, 2, data)
        parts = [b"fragmented ", b"text ", b"message"]
        c.send_frame(False, 1, parts[0])
        c.send_frame(False, 0, parts[1])
        c.send_frame(True, 0, parts[2])
        c.expect("fragmented", 1, b"".join(parts))
        c.send_frame(True, 9, b"ping-123")
        c.expect("ping", 10, b"ping-123")
        close = struct.pack("!H", 1000) + b"bye"
        c.send_frame(True, 8, close)
        fin, op, data = c.recv_frame()
        if op != 8 or len(data) < 2 or struct.unpack("!H", data[:2])[0] != 1000:
            raise Failure("close echo: opcode %d payload %r" % (op, data))
    finally:
        sock.close()


def main():
    if len(sys.argv) not in (3, 4):
        print("usage: ws_echo_client.py HOST PORT [SECONDS]", file=sys.stderr)
        return 2
    host, port = sys.argv[1], int(sys.argv[2])
    seconds = float(sys.argv[3]) if len(sys.argv) == 4 else 120.0
    try:
        run(host, port, seconds)
    except (Failure, OSError) as e:
        print(f"ws_echo_client: FAIL {e}")
        return 1
    print("ws_echo_client: ok")
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
