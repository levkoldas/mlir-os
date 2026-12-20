#!/usr/bin/env python3
"""Host peer for the guest's TCP test (guest/test/net/tcp_host_test.mlir).

QEMU's user network maps the guest's connections to 10.0.2.2:PORT onto
127.0.0.1:PORT here, and hostfwd rules map host ports onto guest ports.
In the namespace cases (tools/netns_tcp.sh) the guest reaches this
process's own Linux TCP stack directly: TCP_PEER_BIND=10.0.2.2 binds the
listeners there instead of 127.0.0.1.

1. Runs tools/udp_echo_probe.py against the hostfwd'd UDP echo port (the
   guest's UDP test expects it in every user-network case) at --udp-host
   (default 127.0.0.1); without --udp it is skipped (the namespace relay
   probes the guest itself).  --family 6 runs the probe over IPv6 (the
   netns IPv6 case probes the all-nodes group ff02::1%tap0) and listens
   on TCP_PEER_BIND as an IPv6 address.
2. Accepts the guest's control connection on BIND:CTRL_PORT and sends
   "MODE <mode>\\n".
3. Echo phase (every mode): echoes ECHO_BYTES bytes back to the guest as
   they arrive (the guest checks them: guest-initiated connection, data
   both ways).
4. Mode:
   echo   nothing more.
   bulk   accepts the guest's connection on BIND:SINK_PORT, receives until
          EOF while hashing (SHA-256), sends 64 MiB of random bytes back and
          closes, then reads "DIGEST <hex> <bytes> <ns>" and "RDIGEST <hex>
          <bytes> <ns>" on the control connection and compares lengths and
          digests in both directions.
   streams  sends "STREAMS <n>\n" (--streams, default 4) and accepts the
          guest's n concurrent connections on BIND:SINK_PORT, one sink
          thread per connection (iperf -P style; hashlib releases the GIL,
          so the streams are hashed in parallel) receiving until EOF while
          hashing (SHA-256) and then closing; reads one "SDIGEST <hex>
          <bytes>" per stream and "SDONE <bytes> <ns>" on the control
          connection and requires the guest's per-stream digests and
          lengths to equal the received ones (as multisets: the guest's
          stream order need not be the accept order).
   http   waits for "READY", fetches http://127.0.0.1:HTTP_PORT/ with curl
          (status 200, page names ring0), the same URL twice on one
          connection (keep-alive), a chunked POST and two GET /bytes/<n>
          on one connection whose ~4 KiB heads go one byte per segment
          (the server's resumed head parse); serves the guest's
          http_get on BIND:WEB_PORT (/len, /chunked, /close).
   https  waits for "READY", takes the guest's two TLS identity
          certificates from its serial log SERIAL (the PEM blocks `net cert`
          printed whose SHA-256 equal the "tls: identity sha256 <hex>"
          (ECDSA) and "tls: identity mldsa65 sha256 <hex>" console lines)
          as the CA bundle for three HTTPS GETs of https://10.0.2.15/ (the
          guest's address, an iPAddress in both certificates) connected to
          127.0.0.1:HTTPS_PORT, each requiring certificate verification,
          TLSv1.3 and status 200: curl -v with OpenSSL's default
          signature_algorithms (mldsa65 first, so the guest must answer
          with its ML-DSA-65 certificate: "/ id-ml-dsa-65"), then
          openssl s_client -sigalgs mldsa65 ("Peer signature type:
          mldsa65") and -sigalgs ecdsa_secp256r1_sha256 (the ECDSA
          certificate); prints "tcp_peer: identity sha256 <hex>" and
          "tcp_peer: identity mldsa65 sha256 <hex>".
   ws     waits for "READY", runs tools/ws_echo_client.py against
          127.0.0.1:HTTP_PORT.
   It then sends "DONE ok" or "DONE fail <reason>" to the guest and waits
   for the guest to close the control connection.
   oob    urgent data both ways on the control connection with BSD
          sockets (send/recv MSG_OOB, SIOCATMARK, SO_OOBINLINE):
          host -> guest "abc", MSG_OOB "X", "def" (the guest reads "abc",
          is at the mark, gets 'X' out of band, then "def"); guest -> host
          urgent "PQR" and "ST\\n": here "PQ" ends at the mark, MSG_OOB
          returns "R", the stream continues "ST"; with SO_OOBINLINE set the
          host sends "INLINE\\n", the guest switches to OOBINLINE and sends
          urgent "UVW" and "XY\\n": the mark is after "UV" and "W" stays in
          the stream; host -> guest "ghi", MSG_OOB "Y", "jkl" (the guest
          reads "ghi", "Yjkl" in line); the guest answers "OOB ok".
   reorder  (behind tools/tap_relay.py reordering and duplicating frames)
          the guest sends REORDER_BYTES of the pattern byte i = (7 i +
          (i >> 16)) mod 256, the host checks every byte and sends the same
          pattern back; the guest checks it and reports its tcp_info as
          "STATS reo=<reo_wnd_mult> rounds=<reo_wnd growth rounds>
          dsack_rx=<n> dsack_tx=<n> undo=<n> retx=<n>"; the host requires
          D-SACKs both ways, a grown reordering window and at least one
          undone spurious recovery.
   ecn    (behind tools/tap_relay.py marking CE both ways) the reorder
          transfer, then "STATS ecn=<0|1> ce=<n> cuts=<n> rcvbuf=<bytes>":
          the host requires ECN negotiated, CE marks received and cwnd
          reductions for ECE on the guest.
Prints "tcp_peer: <mode> ok ..." and exits 0 on success, else 1.

The guest learns CTRL_PORT, SINK_PORT and WEB_PORT from its boot command
line (ports= ctrl, sink, web; tools/verify.sh allocates them).

usage: tcp_peer.py MODE --ctrl CTRL_PORT [--sink SINK_PORT] [--web WEB_PORT]
                   [--udp UDP_PORT] [--udp-host HOST] [--family 4|6]
                   [--http HTTP_PORT] [--https HTTPS_PORT] [--serial SERIAL]
                   [--seconds SECONDS] [--streams N]

SECONDS (default 170) bounds the exchange from helper startup. Bulk cases
allow 290 s of a 300 s boot, including startup and the UDP probe. From the
control connection, bulk also has a 230 s cap for the guest’s 240 s test
watchdog. Within those bounds the peer waits up to 60 s for more bulk
data in either direction and 30 s for each control exchange.
"""
import argparse
import contextlib
import fcntl
import hashlib
from http.client import parse_headers
import re
import os
import socket
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import done, listen, readline, ready, recv_exact, with_echo_probe

GET_BODY = bytes((i * 7) & 255 for i in range(100000))
ECHO_BYTES = 1 << 20
BACK_BYTES = 64 << 20
BULK_SESSION = 230
BULK_IDLE = 60
CONTROL_IDLE = 30
REORDER_BYTES = 8 << 20
SIOCATMARK = 0x8905
BIND = os.environ.get("TCP_PEER_BIND", "127.0.0.1")
HERE = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print("tcp_peer: " + msg, flush=True)


def atmark(conn):
    return struct.unpack("i", fcntl.ioctl(conn.fileno(), SIOCATMARK, b"\0\0\0\0"))[0] != 0


def wait_mark(conn, deadline):
    while not atmark(conn):
        if time.monotonic() > deadline:
            raise RuntimeError("urgent mark never reached")
        time.sleep(0.001)


def recv_oob(conn, deadline):
    """MSG_OOB read, retried while the byte has not arrived (EAGAIN)."""
    while True:
        conn.setblocking(False)
        try:
            return conn.recv(1, socket.MSG_OOB)
        except BlockingIOError:
            if time.monotonic() > deadline:
                raise RuntimeError("out-of-band byte never arrived") from None
            time.sleep(0.001)
        finally:
            conn.setblocking(True)


def oob(ctrl, deadline):
    ctrl.sendall(b"abc")
    ctrl.send(b"X", socket.MSG_OOB)
    ctrl.sendall(b"def")
    # Guest -> host out of band: "PQ", urgent "R", "ST\n".
    head = recv_exact(ctrl, 2, deadline)
    if head != b"PQ":
        raise RuntimeError(f"data before the mark {head!r}, want b'PQ'")
    wait_mark(ctrl, deadline)
    byte = recv_oob(ctrl, deadline)
    if byte != b"R":
        raise RuntimeError(f"out-of-band byte {byte!r}, want b'R'")
    rest = readline(ctrl, deadline)
    if rest != "ST":
        raise RuntimeError(f"data after the mark {rest!r}, want 'ST'")
    # In line.
    ctrl.setsockopt(socket.SOL_SOCKET, socket.SO_OOBINLINE, 1)
    ctrl.sendall(b"INLINE\n")
    data, mark_at = b"", None
    while not data.endswith(b"\n"):
        if mark_at is None and data and atmark(ctrl):
            mark_at = len(data)
        ctrl.settimeout(max(0.1, deadline - time.monotonic()))
        b = ctrl.recv(64)
        if not b:
            raise RuntimeError(f"control connection closed (got {data!r})")
        data += b
    if data != b"UVWXY\n" or mark_at != 2:
        raise RuntimeError(f"in-line urgent data {data!r} with the mark at {mark_at!r}, want b'UVWXY\\n' and 2")
    ctrl.sendall(b"ghi")
    ctrl.send(b"Y", socket.MSG_OOB)
    ctrl.sendall(b"jkl")
    verdict = readline(ctrl, deadline)
    if verdict != "OOB ok":
        raise RuntimeError(f"guest reported {verdict!r}")
    return ("guest's out-of-band 'R' read with MSG_OOB at the mark after 'PQ', 'W' in line "
            "with SO_OOBINLINE at the mark after 'UV'; guest got 'X' out of band and 'Y' in line")


def pattern_block(k):
    """64 KiB block k of the reorder pattern: byte i = (7 i + (i >> 16)) mod 256."""
    base = bytes((j * 7) & 255 for j in range(65536))
    return base.translate(bytes((x + k) & 255 for x in range(256)))


def pattern_both_ways(ctrl, deadline):
    """REORDER_BYTES of the pattern from the guest (checked) and back."""
    blocks = REORDER_BYTES >> 16
    got = 0
    for k in range(blocks):
        want = pattern_block(k)
        part = recv_exact(ctrl, len(want), deadline)
        if part != want:
            off = next(i for i in range(len(want)) if part[i] != want[i])
            raise RuntimeError("guest data differs at byte %d" % (got + off))
        got += len(part)
    for k in range(blocks):
        ctrl.settimeout(max(1, deadline - time.monotonic()))
        ctrl.sendall(pattern_block(k))
    return got


def stats_line(ctrl, deadline, keys):
    line = readline(ctrl, deadline)
    fields = dict(f.split("=", 1) for f in line.split()[1:]) if line.startswith("STATS ") else {}
    try:
        return line, {k: int(fields[k]) for k in keys}
    except (KeyError, ValueError):
        raise RuntimeError(f"bad stats line {line!r}") from None


def ecn(ctrl, deadline):
    got = pattern_both_ways(ctrl, deadline)
    line, stats = stats_line(ctrl, deadline, ("ecn", "ce", "cuts", "rcvbuf"))
    if stats["ecn"] != 1 or stats["ce"] < 1 or stats["cuts"] < 1:
        raise RuntimeError(f"guest {line}: want ECN negotiated, CE marks received and ECE cwnd cuts")
    return "%d bytes each way checked; guest %s" % (got, line[6:])


def reorder(ctrl, deadline):
    got = pattern_both_ways(ctrl, deadline)
    line, stats = stats_line(ctrl, deadline, ("reo", "rounds", "dsack_rx", "dsack_tx", "undo", "retx"))
    if stats["dsack_rx"] < 1 or stats["dsack_tx"] < 1 or stats["rounds"] < 1 or stats["undo"] < 1:
        raise RuntimeError(f"guest {line}: want D-SACKs both ways, reo_wnd growth and an undo")
    return "%d bytes each way checked; guest %s" % (got, line[6:])


def _wait(deadline, idle):
    left = deadline - time.monotonic()
    if idle is None:
        return max(0.1, left)
    if left <= 0:
        raise TimeoutError("bulk exchange deadline expired")
    return min(idle, left)


def _send_bulk(conn, data, deadline, idle):
    view = memoryview(data)
    while view:
        conn.settimeout(_wait(deadline, idle))
        n = conn.send(view)
        if not n:
            raise RuntimeError("connection closed during send")
        view = view[n:]


def echo_phase(conn, deadline, idle=None):
    done = 0
    while done < ECHO_BYTES:
        conn.settimeout(_wait(deadline, idle))
        b = conn.recv(min(65536, ECHO_BYTES - done))
        if not b:
            raise RuntimeError("guest closed during echo after %d bytes" % done)
        if idle is None:
            conn.sendall(b)
        else:
            _send_bulk(conn, b, deadline, idle)
        done += len(b)
    return done


def _recv_bulk(conn, deadline, idle):
    buf = memoryview(bytearray(1 << 20))
    h = hashlib.sha256()
    total = 0
    while True:
        conn.settimeout(_wait(deadline, idle))
        try:
            n = conn.recv_into(buf)
        except TimeoutError as e:
            raise TimeoutError(f"receive timed out after {total} bytes") from e
        if not n:
            return total, h.hexdigest()
        h.update(buf[:n])
        total += n


def _bulk_digest(ctrl, tag, deadline):
    end = min(deadline, time.monotonic() + CONTROL_IDLE)
    line = readline(ctrl, end, limit=112)
    if time.monotonic() >= end:
        raise TimeoutError(f"timed out waiting for {tag}")
    parts = line.split()
    if len(parts) != 4 or parts[0] != tag:
        raise RuntimeError(f"bad {tag} line {line!r}")
    return parts[1], int(parts[2]), int(parts[3])


def bulk(ctrl, sink, deadline):
    sink.settimeout(_wait(deadline, CONTROL_IDLE))
    conn, _ = sink.accept()
    with conn:
        t0 = time.monotonic()
        total, digest = _recv_bulk(conn, deadline, BULK_IDLE)
        secs = time.monotonic() - t0
        back = hashlib.sha256()
        for sent in range(0, BACK_BYTES, 1 << 20):
            block = os.urandom(min(1 << 20, BACK_BYTES - sent))
            _send_bulk(conn, block, deadline, BULK_IDLE)
            back.update(block)
    gdigest, gbytes, gns = _bulk_digest(ctrl, "DIGEST", deadline)
    mib = total / (1 << 20)
    rate = mib / secs if secs > 0 else 0.0
    if gbytes != total or gdigest != digest:
        raise RuntimeError("mismatch: host %d bytes %s, guest %d bytes %s"
                           % (total, digest, gbytes, gdigest))
    rdigest, rbytes, rns = _bulk_digest(ctrl, "RDIGEST", deadline)
    want = back.hexdigest()
    if rbytes != BACK_BYTES or rdigest != want:
        raise RuntimeError("returned data mismatch: sent %d bytes %s, guest got %d bytes %s"
                           % (BACK_BYTES, want, rbytes, rdigest))
    rrate = (rbytes / (1 << 20)) / (rns / 1e9) if rns > 0 else 0.0
    return ("%d bytes sha256 %s, host %.1f s %.1f MiB/s, guest sender %.1f s; "
            "%d bytes back sha256 ok, guest receiver %.1f s %.1f MiB/s") % (
        total, gdigest, secs, rate, gns / 1e9, rbytes, rns / 1e9, rrate)


def sink_stream(conn, deadline, out, k):
    """One stream of `streams`: receive until EOF hashing, then close."""
    h = hashlib.sha256()
    total = 0
    try:
        while True:
            conn.settimeout(max(0.1, deadline - time.monotonic()))
            b = conn.recv(1 << 20)
            if not b:
                break
            h.update(b)
            total += len(b)
        out[k] = (h.hexdigest(), total)
    except OSError as e:
        out[k] = e
    finally:
        conn.close()


def streams(ctrl, sink, n, deadline):
    ctrl.sendall(("STREAMS %d\n" % n).encode())
    out = [None] * n
    threads = []
    t0 = time.monotonic()
    for k in range(n):
        sink.settimeout(max(1, deadline - time.monotonic()))
        conn, _ = sink.accept()
        t = threading.Thread(target=sink_stream, args=(conn, deadline, out, k), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join(max(0.1, deadline - time.monotonic()))
    secs = time.monotonic() - t0
    for k, r in enumerate(out):
        if not isinstance(r, tuple):
            raise RuntimeError("stream %d: %s" % (k, r or "did not end"))
    guest = []
    for _ in range(n):
        parts = readline(ctrl, deadline).split()
        if len(parts) != 3 or parts[0] != "SDIGEST":
            raise RuntimeError("bad stream digest line {!r}".format(" ".join(parts)))
        guest.append((parts[1], int(parts[2])))
    parts = readline(ctrl, deadline).split()
    if len(parts) != 3 or parts[0] != "SDONE":
        raise RuntimeError("bad streams summary line {!r}".format(" ".join(parts)))
    gbytes, gns = int(parts[1]), int(parts[2])
    if sorted(guest) != sorted(out):
        raise RuntimeError(f"stream mismatch: host {sorted(out)}, guest {sorted(guest)}")
    total = sum(b for _, b in out)
    if gbytes != total:
        raise RuntimeError("guest reports %d bytes, host received %d" % (gbytes, total))
    rate = total / (1 << 20) / secs if secs > 0 else 0.0
    grate = total / (1 << 20) / (gns / 1e9) if gns > 0 else 0.0
    return ("%d streams, %d bytes, every stream's sha256 ok, host %.1f s %.1f MiB/s, "
            "guest %.1f s %.1f MiB/s") % (n, total, secs, rate, gns / 1e9, grate)


def curl(args, timeout=30):
    return subprocess.run(["curl"] + args, capture_output=True, timeout=timeout)


def http(port):
    url = "http://127.0.0.1:%d/" % port
    r = curl(["-s", "-o", "-", "-w", "\n%{http_code}", url])
    body, _, code = r.stdout.rpartition(b"\n")
    if r.returncode != 0 or code != b"200" or b"ring0" not in body:
        raise RuntimeError("GET / failed: rc %d code %r body %r" % (r.returncode, code, body[:200]))
    r = curl(["-sv", "-o", "/dev/null", "-o", "/dev/null", url, url])
    err = r.stderr.decode(errors="replace")
    if r.returncode != 0 or not re.search(r"Re-?using existing (\S+ )?connection", err):
        raise RuntimeError("keep-alive not used: rc %d\n%s" % (r.returncode, err[-800:]))
    # POST /echo (a guest test route, at most 64 KiB of content) answers
    # with the content.
    data = bytes((i * 7) & 255 for i in range(60000))
    r = subprocess.run(["curl", "-s", "-H", "Transfer-Encoding: chunked",
                        "--data-binary", "@-", url + "echo"],
                       input=data, capture_output=True, timeout=30)
    if r.returncode != 0 or r.stdout != data:
        raise RuntimeError("chunked POST /echo: rc %d, %d bytes back, reply %r" % (
            r.returncode, len(r.stdout), r.stdout[:200]))
    http_pipeline(port)
    trickle = http_trickle(port)
    return ("GET 200, keep-alive reused, chunked POST /echo of %d bytes echoed, "
            "pipelined HEAD/GET /static/1024 and /bytes match, %s") % (len(data), trickle)


def http_pipeline(port):
    requests = [("HEAD", "/static/1024", 1024), ("GET", "/static/1024", 1024),
                ("GET", "/bytes/1024", 1024), ("GET", "/bytes/16384", 16384),
                ("GET", "/bytes/0", 0)]
    with socket.create_connection(("127.0.0.1", port), timeout=30) as sock, sock.makefile("rb") as stream:
        sock.sendall(b"".join(f"{method} {path} HTTP/1.1\r\nHost: ring0\r\n\r\n".encode()
                              for method, path, _ in requests))
        for method, path, n in requests:
            status = stream.readline(4096)
            if not status.startswith(b"HTTP/1.1 200 "):
                raise RuntimeError(f"{method} {path}: {status[:200]!r}")
            headers = parse_headers(stream)
            if headers.get("Content-Length") != str(n) or headers.get("Content-Type") != "application/octet-stream":
                raise RuntimeError(f"{method} {path}: incorrect response headers: {headers}")
            if method == "GET" and stream.read(n) != bytes((i * 31 + (i >> 8)) & 255 for i in range(n)):
                raise RuntimeError(f"{method} {path}: body differs")


def http_trickle(port):
    """Two requests on one connection, each head (about 4 KiB) written one
    byte per segment: the server resumes its head parse across the pieces
    and starts the second request's parse afresh."""
    head = ("GET /bytes/%d HTTP/1.1\r\nHost: ring0\r\nX-Pad: " + "p" * 4000 + "\r\n\r\n")
    s = socket.create_connection(("127.0.0.1", port), timeout=30)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t0 = time.monotonic()
    buf = b""
    for n in (16, 300):
        for b in (head % n).encode():
            s.sendall(bytes((b,)))
        while b"\r\n\r\n" not in buf:
            part = s.recv(65536)
            if not part:
                raise RuntimeError("trickled request: connection closed")
            buf += part
        hdr, _, buf = buf.partition(b"\r\n\r\n")
        if not hdr.startswith(b"HTTP/1.1 200"):
            raise RuntimeError("trickled request: %r" % hdr[:200])
        while len(buf) < n:
            part = s.recv(65536)
            if not part:
                raise RuntimeError("trickled request: body cut short")
            buf += part
        want = bytes((i * 31 + (i >> 8)) & 255 for i in range(n))
        if buf[:n] != want:
            raise RuntimeError("trickled request: body differs")
        buf = buf[n:]
    s.close()
    return "two 4 KiB heads byte by byte answered in %.2f s" % (time.monotonic() - t0)


def guest_identity(serial):
    """((ecdsa sha256 hex, PEM), (mldsa65 sha256 hex, PEM)) of the TLS
    identity in the guest's serial log: the last identity lines and the
    PEM blocks whose SHA-256 they name."""
    import base64
    import hashlib
    text = open(serial, "rb").read().decode("ascii", "replace")
    blocks = re.findall(r"-----BEGIN CERTIFICATE-----\n[A-Za-z0-9+/=\n]+?-----END CERTIFICATE-----\n", text)
    ec = re.findall(r"^tls: identity sha256 ([0-9a-f]{64})$", text, re.M)
    ml = re.findall(r"^tls: identity mldsa65 sha256 ([0-9a-f]{64})$", text, re.M)
    if not blocks or not ec or not ml:
        raise RuntimeError("no identity in %s (%d PEM blocks, %d/%d identity lines)" % (serial, len(blocks), len(ec), len(ml)))
    by_digest = {}
    for pem in blocks:
        der = base64.b64decode("".join(pem.splitlines()[1:-1]))
        by_digest[hashlib.sha256(der).hexdigest()] = pem
    out = []
    for name, digest in (("ECDSA", ec[-1]), ("ML-DSA-65", ml[-1])):
        if digest not in by_digest:
            raise RuntimeError(f"no PEM block for the {name} identity line {digest}")
        out.append((digest, by_digest[digest]))
    return out


def s_client(port, cafile, sigalgs):
    """openssl s_client restricted to one signature scheme: GET / over the
    verified TLS 1.3 connection; returns its output."""
    r = subprocess.run(["openssl", "s_client", "-connect", "127.0.0.1:%d" % port, "-tls1_3",
                        "-CAfile", cafile, "-verify_return_error", "-verify_ip", "10.0.2.15",
                        "-sigalgs", sigalgs, "-ign_eof"],
                       input=b"GET / HTTP/1.1\r\nHost: 10.0.2.15\r\nConnection: close\r\n\r\n",
                       capture_output=True, timeout=30)
    out = (r.stdout + r.stderr).decode(errors="replace")
    if r.returncode != 0 or "Verify return code: 0 (ok)" not in out or not re.search(r"^HTTP/1\.1 200", out, re.M):
        raise RuntimeError("s_client -sigalgs %s failed: rc %d\n%s" % (sigalgs, r.returncode, out[-1500:]))
    return out


def https(port, serial):
    import tempfile
    (digest, pem), (mldigest, mlpem) = guest_identity(serial)
    log(f"identity sha256 {digest}")
    log(f"identity mldsa65 sha256 {mldigest}")
    with tempfile.NamedTemporaryFile("w", suffix=".pem") as f:
        f.write(pem + mlpem)
        f.flush()
        r = curl(["-sv", "--cacert", f.name, "--connect-to", "10.0.2.15:443:127.0.0.1:%d" % port,
                  "-o", "-", "-w", "\n%{http_code}", "https://10.0.2.15/"])
        err = r.stderr.decode(errors="replace")
        body, _, code = r.stdout.rpartition(b"\n")
        if r.returncode != 0 or code != b"200":
            raise RuntimeError("https failed: rc %d code %r\n%s" % (r.returncode, code, err[-1500:]))
        if not re.search(r"SSL certificate verify ok|SSL certificate verified|verify result: 0\b", err):
            raise RuntimeError("curl did not verify the certificate:\n" + err[-1500:])
        line = next((l for l in err.splitlines() if re.search(r"(SSL|TLS) connection using TLSv1\.3", l)), "")
        if not line:
            raise RuntimeError("curl did not report a TLSv1.3 connection:\n" + err[-1500:])
        if "id-ml-dsa-65" not in line:
            raise RuntimeError("curl's default signature_algorithms did not get the ML-DSA-65 certificate: " + line)
        ml = s_client(port, f.name, "mldsa65")
        if "Peer signature type: mldsa65" not in ml:
            raise RuntimeError("s_client -sigalgs mldsa65: no mldsa65 CertificateVerify\n" + ml[-1500:])
        ec = s_client(port, f.name, "ecdsa_secp256r1_sha256")
        if "Peer signature type: ecdsa_secp256r1_sha256" not in ec:
            raise RuntimeError("s_client -sigalgs ecdsa_secp256r1_sha256: no ECDSA CertificateVerify\n" + ec[-1500:])
    return ("status 200, certificate verified, " + line.strip("* ").strip() +
            "; s_client mldsa65 and ecdsa_secp256r1_sha256 verified")


def ws(port):
    r = subprocess.run([sys.executable, os.path.join(HERE, "ws_echo_client.py"),
                        "127.0.0.1", str(port), "60"], capture_output=True, timeout=90)
    out = (r.stdout + r.stderr).decode(errors="replace").strip()
    if r.returncode != 0:
        raise RuntimeError("ws_echo_client failed:\n" + out)
    return out.splitlines()[-1] if out else "ok"


def web_server(sock):
    """Serves the guest's http_get: /len (Content-Length), /chunked
    (chunked transfer coding) and /close (close-delimited), each GET_BODY."""
    while True:
        try:
            conn, _ = sock.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(10)
            head = b""
            while b"\r\n\r\n" not in head:
                b = conn.recv(4096)
                if not b:
                    break
                head += b
            line = head.split(b"\r\n", 1)[0].split()
            path = line[1].decode() if len(line) >= 2 else ""
            if path == "/len":
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                             % len(GET_BODY) + GET_BODY)
            elif path == "/chunked":
                out = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                for i in range(0, len(GET_BODY), 30000):
                    part = GET_BODY[i:i + 30000]
                    out += b"%x;ext=1\r\n" % len(part) + part + b"\r\n"
                conn.sendall(out + b"0\r\nX-Trailer: yes\r\n\r\n")
            elif path == "/close":
                conn.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + GET_BODY)
            else:
                conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("mode", choices=("echo", "bulk", "streams", "http", "https", "ws", "oob",
                                     "reorder", "ecn"))
    ap.add_argument("--ctrl", type=int, required=True)
    ap.add_argument("--sink", type=int)
    ap.add_argument("--web", type=int)
    ap.add_argument("--udp", type=int)
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--family", type=int, choices=(4, 6), default=4)
    ap.add_argument("--http", type=int)
    ap.add_argument("--https", type=int)
    ap.add_argument("--serial")
    ap.add_argument("--seconds", type=int, default=170)
    ap.add_argument("--streams", type=int, default=4, choices=range(1, 17), metavar="N")
    a = ap.parse_args()
    need = {"bulk": ("sink",), "streams": ("sink",), "http": ("web", "http"), "https": ("https", "serial"), "ws": ("http",)}
    for opt in need.get(a.mode, ()):
        if getattr(a, opt) is None:
            ap.error(f"mode {a.mode} needs --{opt}")
    deadline = time.monotonic() + a.seconds
    probe = with_echo_probe(a.udp_host, a.udp, deadline, a.family) if a.udp is not None \
        else contextlib.nullcontext()
    with probe as prober:
        ok = session(a, deadline)
        if not ok and a.mode == "bulk" and prober is not None:
            prober.cancel.set()
    if prober is not None and not prober.ok:
        ok = False
    sys.exit(0 if ok else 1)


def session(a, deadline):
    mode, http_port, https_port = a.mode, a.http, a.https
    ctrl_l = listen(BIND, a.ctrl)
    sink = listen(BIND, a.sink, backlog=max(4, a.streams)) if mode in ("bulk", "streams") else None
    if mode == "http":
        threading.Thread(target=web_server, args=(listen(BIND, a.web),), daemon=True).start()
    ready(a.ctrl)
    try:
        ctrl_l.settimeout(_wait(deadline, BULK_SESSION) if mode == "bulk" else deadline - time.monotonic())
        ctrl, peer = ctrl_l.accept()
        idle = None
        if mode == "bulk":
            deadline = min(deadline, time.monotonic() + BULK_SESSION)
            idle = CONTROL_IDLE
            ctrl.settimeout(_wait(deadline, idle))
        ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        ctrl.sendall((f"MODE {mode}\n").encode())
        n = echo_phase(ctrl, deadline, idle)
        log("echo ok %d bytes from guest %s:%d" % (n, peer[0], peer[1]))
        detail = ""
        if mode == "bulk":
            detail = bulk(ctrl, sink, deadline)
        elif mode == "streams":
            detail = streams(ctrl, sink, a.streams, deadline)
        elif mode == "oob":
            detail = oob(ctrl, deadline)
        elif mode == "reorder":
            detail = reorder(ctrl, deadline)
        elif mode == "ecn":
            detail = ecn(ctrl, deadline)
        elif mode in ("http", "https", "ws"):
            line = readline(ctrl, deadline)
            if line != "READY":
                raise RuntimeError(f"expected READY, got {line!r}")
            try:
                detail = {"http": lambda: http(http_port),
                          "https": lambda: https(https_port, a.serial),
                          "ws": lambda: ws(http_port)}[mode]()
            except Exception:
                done(ctrl, False)
                raise
            done(ctrl, True)
        # The guest closes the control connection when its test is over
        # (http: after its http_get requests to this host).
        while True:
            ctrl.settimeout(_wait(deadline, idle))
            if not ctrl.recv(4096):
                break
        log(f"{mode} ok {detail}")
        ctrl.close()
        return True
    except Exception as e:
        log(f"{mode} FAILED: {e}")
        return False

if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    main()
