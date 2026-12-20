#!/usr/bin/env python3
"""Host side of the guest's HTTP/3 test (guest/test/net/quic/h3_host_test.mlir).

QEMU's user network maps the guest's connection to 10.0.2.2:CTRL_PORT onto
127.0.0.1:CTRL_PORT here (the guest reads CTRL_PORT from its boot command
line, ports= ctrl), and a hostfwd rule maps UDP H3_PORT onto the guest's
UDP 443.

1. Runs tools/udp_echo_probe.py against the hostfwd'd UDP echo port (the
   guest's UDP echo test expects it in every user-network case).
2. Accepts the guest's control connection on 127.0.0.1:CTRL_PORT and waits for
   "READY" (the guest has started its HTTP/3 server, net/quic/h3.mlir).
3. With curl --http3-only (ngtcp2/nghttp3, an independent QUIC and HTTP/3
   implementation):
     GET https://127.0.0.1:H3_PORT/  -> HTTP version 3, status 200, the
         ring0 status page; curl's -v report must show TLSv1.3, HTTP/3 and
         the negotiated ALPN h3
     GET https://127.0.0.1:H3_PORT/bytes/1048576 -> HTTP version 3, 1 MiB
         whose SHA-256 matches byte i = (31 i + (i >> 8)) mod 256
4. Sends "STATS?"; the guest answers with its h3_stat 4..9 QPACK counters
   since READY and they are logged (see qpack_stats for what is asserted).
5. Sends "DONE ok" or "DONE fail" and waits for the guest to close.
Prints "quic_peer: ok ..." lines and exits 0 on success, else 1.

With --family 6 (case quic6, inside the netns of tools/netns_tcp.sh) the
control listener binds --bind (fd00:2::2, the address the relay
advertises), the UDP echo probe runs over IPv6 against --udp-host (the
all-nodes group ff02::1%tap0) and curl talks to the guest's own address
(the control connection's source) at H3_PORT (443, no forwarding).

usage: quic_peer.py [--family 4|6] [--bind ADDR] [--udp-host HOST]
                    UDP_ECHO_PORT CTRL_PORT H3_PORT [SECONDS]
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import done, listen, readline, ready, with_echo_probe

BIG = 1 << 20


def log(msg):
    print("quic_peer: " + msg, flush=True)


def curl(url, out):
    # ssls tracing reports the session's negotiated ALPN.
    r = subprocess.run(["curl", "-sk", "--http3-only", "-v", "--trace-config", "ssls",
                        "-o", out, "-w",
                        "%{http_version} %{http_code} %{size_download} %{time_starttransfer} %{time_total}",
                        url],
                       capture_output=True, timeout=60)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def h3(host, port, workdir):
    base = "https://%s:%d" % (f"[{host}]" if ":" in host else host, port)
    page = os.path.join(workdir, "out.html")
    rc, w, err = curl(base + "/", page)
    log("curl / -> rc %d, http_version code size: %s" % (rc, w))
    if rc != 0 or w.split()[:2] != ["3", "200"]:
        raise RuntimeError("GET / failed: rc %d %r\n%s" % (rc, w, err[-2000:]))
    body = open(page, "rb").read()
    if b"<title>ring0</title>" not in body:
        raise RuntimeError(f"status page missing from out.html: {body[:200]!r}")
    tls = [l.strip("* ").strip() for l in err.splitlines() if "SSL connection using TLSv1.3" in l]
    # The request line proves the transfer used HTTP/3 (curl 8.24.0 no
    # longer prints "using HTTP/3").
    using = [l[2:] for l in err.splitlines() if re.fullmatch(r"> [A-Z]+ \S+ HTTP/3", l)]
    alpn = re.findall(r"alpn=([A-Za-z0-9/.-]+)", err)
    if not tls or not using or "h3" not in alpn:
        raise RuntimeError(f"negotiation not reported (TLS {tls!r}, HTTP {using!r}, ALPN {alpn!r})\n{err[-2000:]}")
    log(f"negotiated: {tls[0]}; {using[0]}; ALPN {alpn[0]}")
    log("status page: %d bytes, title ring0" % len(body))
    big = os.path.join(workdir, "bytes.bin")
    rc, w, err = curl("%s/bytes/%d" % (base, BIG), big)
    log("curl /bytes/%d -> rc %d, http_version code size: %s" % (BIG, rc, w))
    if rc != 0 or w.split()[:2] != ["3", "200"]:
        raise RuntimeError("GET /bytes failed: rc %d %r\n%s" % (rc, w, err[-2000:]))
    data = open(big, "rb").read()
    want = hashlib.sha256(bytes(((31 * i + (i >> 8)) & 255) for i in range(BIG))).hexdigest()
    got = hashlib.sha256(data).hexdigest()
    if len(data) != BIG or got != want:
        raise RuntimeError("1 MiB body mismatch: %d bytes sha256 %s, want %s" % (len(data), got, want))
    log(f"1 MiB body sha256 {got} matches")
    # Body throughput (first byte to last) of 5 fetches, median and best:
    # the figure QUIC send-path changes are measured by.
    rates = []
    for _ in range(5):
        rc, w, err = curl("%s/bytes/%d" % (base, BIG), big)
        f = w.split()
        if rc != 0 or f[:3] != ["3", "200", str(BIG)]:
            raise RuntimeError("GET /bytes (timed) failed: rc %d %r\n%s" % (rc, w, err[-2000:]))
        body_s = float(f[4]) - float(f[3])
        rates.append(BIG / (1 << 20) / max(body_s, 1e-6))
    log("1 MiB body throughput MiB/s (5 fetches): %s, median %.1f, best %.1f"
        % (" ".join("%.1f" % r for r in rates), sorted(rates)[2], max(rates)))
    # Three requests on one connection: once the guest's SETTINGS (table
    # capacity 4096, 16 blocked streams) have arrived, nghttp3's encoder
    # may insert into the guest's table and reference it.
    outs = [os.path.join(workdir, "multi%d.html" % i) for i in range(3)]
    cmd = ["curl", "-sk", "--http3-only", "-w", "%{http_version} %{http_code}\\n"]
    for i, o in enumerate(outs):
        cmd += ["-o", o, "%s/?n=%d" % (base, i)]
    r = subprocess.run(cmd, capture_output=True, timeout=60)
    w = r.stdout.decode(errors="replace").split()
    log("curl 3 x / on one connection -> rc %d, %s" % (r.returncode, " ".join(w)))
    if r.returncode != 0 or w != ["3", "200"] * 3:
        raise RuntimeError(f"multi-request connection failed: {r.stderr[-2000:]!r}")


def qpack_stats(line):
    words = line.split()
    if len(words) != 7 or words[0] != "STATS":
        raise RuntimeError(f"bad STATS line {line!r}")
    s = [int(w) for w in words[1:]]
    log("guest h3_stat 4..9 (QPACK inserts received, dynamic references decoded, sections blocked, "
        "inserts sent, dynamic references encoded, acknowledgments received): {}".format(" ".join(map(str, s))))
    # When curl's encoder inserted into the guest's table, its sections
    # referenced those entries and the guest must have decoded them; when
    # curl's decoder allowed a table, the guest's responses used it and
    # curl acknowledged them.
    if s[0] > 0 and s[1] == 0:
        raise RuntimeError("curl inserted %d entries but the guest decoded no dynamic references" % s[0])
    if s[3] > 0 and (s[4] == 0 or s[5] == 0):
        raise RuntimeError("guest inserted for curl but its references were not acknowledged")
    log("curl encoder used the guest's dynamic table: {}; guest encoder used curl's: {}".format("yes" if s[0] else "no", "yes" if s[3] else "no"))


def session(bind, family, ctrl_port, h3_port, deadline):
    lsock = listen(bind, ctrl_port)
    ready(ctrl_port)
    try:
        lsock.settimeout(deadline - time.monotonic())
        ctrl, peer = lsock.accept()
        line = readline(ctrl, deadline)
        if line != "READY":
            raise RuntimeError(f"expected READY, got {line!r}")
        log("guest %s:%d ready" % (peer[0], peer[1]))
        with tempfile.TemporaryDirectory() as workdir:
            try:
                h3(peer[0] if family == 6 else "127.0.0.1", h3_port, workdir)
                ctrl.sendall(b"STATS?\n")
                qpack_stats(readline(ctrl, deadline))
            except Exception:
                done(ctrl, False)
                raise
        done(ctrl, True)
        while True:
            ctrl.settimeout(max(0.1, deadline - time.monotonic()))
            if not ctrl.recv(4096):
                break
        ctrl.close()
        log("ok")
        return True
    except Exception as e:
        log(f"FAILED: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--family", type=int, choices=(4, 6), default=4)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("udp_port", type=int)
    ap.add_argument("ctrl_port", type=int)
    ap.add_argument("h3_port", type=int)
    ap.add_argument("seconds", type=int, nargs="?", default=170)
    a = ap.parse_args()
    deadline = time.monotonic() + a.seconds
    with with_echo_probe(a.udp_host, a.udp_port, deadline, a.family) as probe:
        ok = session(a.bind, a.family, a.ctrl_port, a.h3_port, deadline)
    sys.exit(0 if ok and probe.ok else 1)

if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    main()
