#!/usr/bin/env python3
"""Host driver for the guest HTTP/3 server's Retry and 0-RTT cases.

QEMU's user network forwards the guest's TCP connection to 10.0.2.2:CTRL_PORT
onto 127.0.0.1:CTRL_PORT here, and a hostfwd rule maps UDP 127.0.0.1:H3_PORT
onto the guest's UDP 443.

Control protocol (one TCP connection, the guest connects, lines end in \\n):
  host  -> guest  MODE <retry|zrtt|zrtt-reject>
  guest -> host   READY                      (its HTTP/3 server is up)
  ...             host runs curl
  host  -> guest  STATS
  guest -> host   STATS key=value ...        (retry_sent tokens_valid
                                             zrtt_accepted zrtt_rejected
                                             zrtt_packets requests)
  host  -> guest  DONE ok | DONE fail
  then the guest closes the connection.

curl (8.23.0, ngtcp2 1.26 + OpenSSL 4.1 QUIC TLS API: an independent QUIC
and HTTP/3 implementation) reaches the guest through a UDP relay in this
process (127.0.0.1:<ephemeral> -> 127.0.0.1:H3_PORT, one upstream socket
per curl source address).  The relay keeps every datagram so the driver can
check the wire independently of curl: packet types per flow (RFC 9000
§17.2) and, with the TLS secrets curl writes to SSLKEYLOGFILE, the
server's Handshake packets decrypted (RFC 9001 §5: HKDF-Expand-Label "quic
key"/"quic iv"/"quic hp", header protection §5.4, AEAD §5.3; AES-128-GCM,
AES-256-GCM and ChaCha20-Poly1305) to read its EncryptedExtensions
(RFC 8446 §4.3.1): an early_data extension (type 42) there is the server
accepting 0-RTT (RFC 8446 §4.2.10, RFC 9001 §4.6.1-4.6.2); a CRYPTO stream
without a Certificate message is a PSK resumption.

Modes and assertions:
  retry        two curl processes: GET / (the ring0 status page, TLSv1.3,
               HTTP/3, ALPN h3 as in tools/quic_peer.py) and GET
               /bytes/1048576 (SHA-256 of byte i = (31 i + (i >> 8)) mod
               256); the relay must see a Retry packet from the server on
               each flow (RFC 9000 §8.1.2); guest: retry_sent >= 2,
               tokens_valid >= 2, requests >= 2.
  zrtt         one curl process, two transfers on two connections: GET /
               (full handshake, NewSessionTicket), then --next with
               --local-port (a different local port forces a new connection;
               the session ticket stays in curl's in-process cache) GET /
               with --tls-earlydata.  The second transfer must resume and
               send 0-RTT (curl lines below, 0-RTT packets on the relay),
               curl must report acceptance, and the server's
               EncryptedExtensions must carry early_data; guest:
               zrtt_accepted >= 1, zrtt_packets >= 1, requests >= 2.
  zrtt-reject  as zrtt, but the guest declines early data on the resumed
               connection: the second transfer must still succeed (its
               request is retransmitted in 1-RTT packets), the relay must see
               its 0-RTT packets and the decrypted EncryptedExtensions of
               the resumed handshake (no Certificate) must lack early_data;
               guest: zrtt_rejected >= 1, zrtt_accepted == 0,
               requests >= 2.

curl output relied on (`-v --trace-ids --trace-config ssls,http/3`, lines
prefixed "[<transfer>-<connection>] * "; observed against
tools/quic_fake_guest.py, aioquic 1.2.0):
  "> GET / HTTP/3"                                      request line: the
                                                        transfer used HTTP/3
                                                        (curl 8.24.0 dropped
                                                        its "using HTTP/3")
  "SSL reusing session with ALPN 'h3'"                  session resumed
  "SSL session allows 4294967295 bytes of early data, reusing ALPN 'h3'"
                                                        0-RTT attempted
  "[HTTP/3] server did accept 77 bytes of early data"   curl's verdict
  "[HTTP/3] server did not accept 77 bytes of early data"
Curl's verdict is not evidence of rejection with this build: curl
(lib/vquic/cf-ngtcp2-cmn.c, 8.23.0) reads
ngtcp2_conn_get_tls_early_data_rejected2(), but neither curl nor ngtcp2's
OpenSSL crypto backend (crypto/ossl/ossl.c, 1.26.0) ever calls
ngtcp2_conn_tls_early_data_rejected(), so it prints "did accept" even when
the server rejected 0-RTT (seen against aioquic).  zrtt-reject therefore
takes the rejection from the decrypted EncryptedExtensions and prints
curl's verdict line for information; zrtt requires both.  The curl tool
here lacks SSLS-EXPORT ("--ssl-sessions: the installed libcurl version does
not support this"), hence two transfers in one process instead of two
processes sharing a session file.

With --echo-port, tools/udp_echo_probe.py runs alongside against that
hostfwd'd port (the guest's UDP echo test waits for it in every
user-network case) and must pass.  With --fake-guest the driver starts
tools/quic_fake_guest.py (aioquic, from the same venv) as the guest.

The verify case's after_case runs tools/pcap_quic.py on the netdev capture,
e.g. retry: --expect retry-from-guest>=2; zrtt and zrtt-reject:
--expect zrtt-to-guest>=1.

Prints "quic_cases: ..." lines, finally "quic_cases: ok MODE ..." (exit 0)
or "quic_cases: FAIL ..." (exit 1).  Wire analysis is O(captured bytes).

usage: quic_cases.py MODE CTRL_PORT H3_PORT [--echo-port P] [--seconds S]
                     [--fake-guest]
       quic_cases.py --selftest
"""
import argparse
import contextlib
import hashlib
import os
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, hmac
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hostpeer import done, listen, readline, ready, with_echo_probe  # noqa: E402
from pcap_quic import varint, walk  # noqa: E402

MODES = ("retry", "zrtt", "zrtt-reject")
BIG = 1 << 20
STATS_KEYS = ("retry_sent", "tokens_valid", "zrtt_accepted", "zrtt_rejected", "zrtt_packets",
              "requests")
EXT_ALPN, EXT_EARLY_DATA = 16, 42
HS_ENCRYPTED_EXTENSIONS, HS_CERTIFICATE = 8, 11
RESUMED_RE = re.compile(r"SSL reusing session with ALPN 'h3'")
EARLY_ALLOWED_RE = re.compile(r"SSL session allows (\d+) bytes of early data, reusing ALPN 'h3'")
VERDICT_RE = re.compile(r"\[HTTP/3\] server did( not)? accept (\d+) bytes of early data")
REQUEST_H3_RE = re.compile(r"> [A-Z]+ \S+ HTTP/3$")


def log(msg):
    print("quic_cases: " + msg, flush=True)


class CaseError(Exception):
    pass


# -- QUIC packet protection (RFC 9001 §5) --------------------------------------

def hkdf_expand_label(secret, label, length, algo):
    """RFC 8446 §7.1 HKDF-Expand-Label with an empty context."""
    full = b"tls13 " + label
    info = struct.pack("!HB", length, len(full)) + full + b"\x00"
    return HKDFExpand(algo, length, info).derive(secret)


# name, hash, AEAD/HP key length, AEAD class, header protection cipher
SUITES = {
    32: (("TLS_AES_128_GCM_SHA256", hashes.SHA256(), 16, AESGCM, "aes"),
         ("TLS_CHACHA20_POLY1305_SHA256", hashes.SHA256(), 32, ChaCha20Poly1305, "chacha")),
    48: (("TLS_AES_256_GCM_SHA384", hashes.SHA384(), 32, AESGCM, "aes"),),
}


def decode_pn(largest, truncated, nbits):
    """RFC 9000 Appendix A.3."""
    expected = largest + 1
    win = 1 << nbits
    hwin, mask = win // 2, win - 1
    candidate = (expected & ~mask) | truncated
    if candidate <= expected - hwin and candidate < (1 << 62) - win:
        return candidate + win
    if candidate > expected + hwin and candidate >= win:
        return candidate - win
    return candidate


class PacketKeys:
    def __init__(self, secret, suite):
        self.suite, algo, klen, aead, self.hp_kind = suite[0], suite[1], suite[2], suite[3], suite[4]
        self.key = hkdf_expand_label(secret, b"quic key", klen, algo)
        self.iv = hkdf_expand_label(secret, b"quic iv", 12, algo)
        self.hp = hkdf_expand_label(secret, b"quic hp", klen, algo)
        self.aead = aead(self.key)

    def mask(self, sample):
        if self.hp_kind == "chacha":
            return Cipher(algorithms.ChaCha20(self.hp, sample), mode=None).encryptor().update(bytes(5))
        return Cipher(algorithms.AES(self.hp), modes.ECB()).encryptor().update(sample)[:5]

    def open(self, pkt, pn_offset, largest_pn):
        """Remove header protection and decrypt one packet (pkt is exactly the
        packet; pn_offset is where its packet number starts).  Returns
        (packet number, plaintext); raises InvalidTag on a wrong key."""
        sample = pkt[pn_offset + 4:pn_offset + 20]
        if len(sample) < 16:
            raise CaseError("packet too short for a header protection sample")
        m = self.mask(bytes(sample))
        hdr = bytearray(pkt[:pn_offset + 4])
        hdr[0] ^= m[0] & (0x0F if hdr[0] & 0x80 else 0x1F)
        pn_len = (hdr[0] & 3) + 1
        for k in range(pn_len):
            hdr[pn_offset + k] ^= m[1 + k]
        truncated = int.from_bytes(hdr[pn_offset:pn_offset + pn_len], "big")
        pn = decode_pn(largest_pn, truncated, 8 * pn_len)
        nonce = bytes(a ^ b for a, b in zip(self.iv, pn.to_bytes(12, "big"), strict=True))
        aad = bytes(hdr[:pn_offset + pn_len])
        return pn, self.aead.decrypt(nonce, bytes(pkt[pn_offset + pn_len:]), aad)


def handshake_crypto_frames(plain):
    """CRYPTO frame (offset, data) pairs of a Handshake packet payload; only
    the frames RFC 9000 §12.4 allows there are accepted."""
    try:
        return _handshake_crypto_frames(plain)
    except IndexError:
        raise CaseError("truncated frame in a Handshake packet") from None


def _handshake_crypto_frames(plain):
    out, i = [], 0
    while i < len(plain):
        ftype, i = varint(plain, i)
        if ftype in (0x00, 0x01):
            continue
        if ftype in (0x02, 0x03):
            _, i = varint(plain, i)
            _, i = varint(plain, i)
            count, i = varint(plain, i)
            _, i = varint(plain, i)
            for _ in range(2 * count + (3 if ftype == 0x03 else 0)):
                _, i = varint(plain, i)
        elif ftype == 0x06:
            off, i = varint(plain, i)
            n, i = varint(plain, i)
            if i + n > len(plain):
                raise CaseError("CRYPTO frame runs past its packet")
            out.append((off, bytes(plain[i:i + n])))
            i += n
        elif ftype == 0x1C:
            _, i = varint(plain, i)
            _, i = varint(plain, i)
            n, i = varint(plain, i)
            i += n
        else:
            raise CaseError(f"frame type 0x{ftype:x} in a Handshake packet (RFC 9000 §12.4)")
    return out


def assemble(chunks):
    stream = bytearray()
    for off, data in sorted(chunks):
        if off > len(stream):
            break
        stream += data[len(stream) - off:]
    return bytes(stream)


def handshake_messages(stream):
    """(type, body) of every complete TLS handshake message (RFC 8446 §4)."""
    msgs, i = [], 0
    while i + 4 <= len(stream):
        n = int.from_bytes(stream[i + 1:i + 4], "big")
        if i + 4 + n > len(stream):
            break
        msgs.append((stream[i], stream[i + 4:i + 4 + n]))
        i += 4 + n
    return msgs


def extensions(body):
    """Extension type -> data of an EncryptedExtensions body (RFC 8446 §4.3.1)."""
    total = struct.unpack("!H", body[0:2])[0]
    exts, i = {}, 2
    while i + 4 <= 2 + total:
        etype, n = struct.unpack("!HH", body[i:i + 4])
        exts[etype] = body[i + 4:i + 4 + n]
        i += 4 + n
    return exts


def read_keylog(path):
    secrets = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 3:
                secrets.setdefault(parts[0], []).append(bytes.fromhex(parts[2]))
    return secrets


def server_handshake(datagrams, secrets):
    """Decrypt the server's Handshake packets of one flow with whichever
    SERVER_HANDSHAKE_TRAFFIC_SECRET opens them.  Returns (suite name, TLS
    handshake message types, EncryptedExtensions extensions)."""
    packets = [(d[s:e], pn - s) for d in datagrams for kind, s, pn, e in walk(d) if kind == "handshake"]
    if not packets:
        raise CaseError("no Handshake packets from the server")
    for secret in secrets:
        for suite in SUITES.get(len(secret), ()):
            keys = PacketKeys(secret, suite)
            try:
                largest, plain = keys.open(*packets[0], -1)
            except InvalidTag:
                continue
            chunks = handshake_crypto_frames(plain)
            for k, (pkt, pn_offset) in enumerate(packets[1:], 1):
                try:
                    pn, plain = keys.open(pkt, pn_offset, largest)
                except InvalidTag:
                    raise CaseError("server Handshake packet %d does not open with the key of "
                                    "packet 0" % k) from None
                largest = max(largest, pn)
                chunks += handshake_crypto_frames(plain)
            msgs = handshake_messages(assemble(chunks))
            if not msgs or msgs[0][0] != HS_ENCRYPTED_EXTENSIONS:
                raise CaseError("server Handshake CRYPTO stream does not start with "
                                "EncryptedExtensions (types %r)" % [t for t, _ in msgs])
            return keys.suite, [t for t, _ in msgs], extensions(msgs[0][1])
    raise CaseError("no SERVER_HANDSHAKE_TRAFFIC_SECRET in curl's key log opens the "
                    "server's Handshake packets")


# -- UDP relay between curl and the hostfwd port -------------------------------

class Flow:
    def __init__(self, index, addr, upstream_port):
        self.index, self.addr = index, addr
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.connect(("127.0.0.1", upstream_port))
        self.to_server, self.to_client = [], []
        self.refused = 0


def packet_kinds(datagrams):
    counts = {}
    for d in datagrams:
        for kind, _, _, _ in walk(d):
            counts[kind] = counts.get(kind, 0) + 1
    return counts


class Relay(threading.Thread):
    def __init__(self, upstream_port):
        super().__init__(daemon=True)
        self.upstream = upstream_port
        self.front = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.front.bind(("127.0.0.1", 0))
        self.port = self.front.getsockname()[1]
        self.flows = []
        self.by_addr = {}
        self.stopping = threading.Event()

    def run(self):
        while not self.stopping.is_set():
            socks = [self.front] + [f.sock for f in self.flows]
            ready, _, _ = select.select(socks, [], [], 0.1)
            for s in ready:
                if s is self.front:
                    data, addr = self.front.recvfrom(65535)
                    flow = self.by_addr.get(addr)
                    if flow is None:
                        flow = Flow(len(self.flows), addr, self.upstream)
                        self.flows.append(flow)
                        self.by_addr[addr] = flow
                    flow.to_server.append(data)
                    flow.sock.send(data)
                    continue
                flow = next(f for f in self.flows if f.sock is s)
                try:
                    data = s.recv(65535)
                except ConnectionRefusedError:
                    flow.refused += 1
                    continue
                flow.to_client.append(data)
                self.front.sendto(data, flow.addr)

    def stop(self):
        self.stopping.set()
        self.join()
        for f in self.flows:
            f.sock.close()
        self.front.close()


# -- curl ----------------------------------------------------------------------

def transfer_args(out):
    return ["-sk", "--http3-only", "-v", "--trace-ids", "--trace-config", "ssls,http/3",
            "-o", out, "-w", "%{http_version} %{http_code} %{size_download}\\n"]


def run_curl(args, keylog):
    env = dict(os.environ, SSLKEYLOGFILE=keylog)
    r = subprocess.run(["curl"] + args, capture_output=True, timeout=120, env=env)
    return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def transfer_lines(err, n):
    prefix = "[%d-" % n
    return [l for l in err.splitlines() if l.startswith(prefix)]


def check_page(path, err):
    body = open(path, "rb").read()
    if b"<title>ring0</title>" not in body:
        raise CaseError(f"status page missing from {path}: {body[:200]!r}")
    tls = [l for l in err if "SSL connection using TLSv1.3" in l]
    using = [l for l in err if REQUEST_H3_RE.search(l)]
    alpn = re.findall(r"alpn=([A-Za-z0-9/.-]+)", "\n".join(err))
    if not tls or not using or "h3" not in alpn:
        raise CaseError(f"negotiation not reported (TLS {tls!r}, HTTP/3 request {using!r}, ALPN {alpn!r})")
    return "%d-byte status page; %s; ALPN h3" % (len(body), tls[0].split("* ", 1)[-1])


def check_big(path):
    data = open(path, "rb").read()
    want = hashlib.sha256(bytes(((31 * i + (i >> 8)) & 255) for i in range(BIG))).hexdigest()
    got = hashlib.sha256(data).hexdigest()
    if len(data) != BIG or got != want:
        raise CaseError("1 MiB body mismatch: %d bytes sha256 %s, want %s" % (len(data), got, want))
    return f"1 MiB body sha256 {got} matches"


def expect_status(rc, w, what, err):
    if rc != 0 or any(line.split()[:2] != ["3", "200"] for line in w):
        raise CaseError("%s failed: curl rc %d, write-out %r\n%s" % (what, rc, w, "\n".join(err[-40:])))


def free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def case_retry(relay, workdir):
    url = "https://127.0.0.1:%d" % relay.port
    for n, (path, check) in enumerate((("/", None), ("/bytes/%d" % BIG, check_big))):
        out = os.path.join(workdir, "body%d" % n)
        rc, w, err = run_curl(transfer_args(out) + [url + path], os.path.join(workdir, "keys%d" % n))
        lines = transfer_lines(err, 0)
        expect_status(rc, w.splitlines(), "GET " + path, lines)
        log(f"curl GET {path} -> {w.strip()}")
        log(check(out) if check else check_page(out, lines))
    if len(relay.flows) != 2:
        raise CaseError("expected 2 QUIC flows on the relay, saw %d" % len(relay.flows))
    for f in relay.flows:
        server, client = packet_kinds(f.to_client), packet_kinds(f.to_server)
        log("flow %d (curl port %d): server sent %r, curl sent %r, upstream refused %d"
            % (f.index, f.addr[1], server, client, f.refused))
        if server.get("retry", 0) < 1:
            raise CaseError("flow %d: no Retry packet from the server" % f.index)


def case_zrtt(relay, workdir, reject):
    url = "https://127.0.0.1:%d/" % relay.port
    keylog = os.path.join(workdir, "keys")
    local = free_udp_port()
    args = (transfer_args(os.path.join(workdir, "page0")) + ["--tls-earlydata", url, "--next"]
            + transfer_args(os.path.join(workdir, "page1"))
            + ["--tls-earlydata", "--local-port", str(local), url])
    rc, w, err = run_curl(args, keylog)
    first, second = transfer_lines(err, 0), transfer_lines(err, 1)
    expect_status(rc, w.splitlines(), "GET / twice", first + second)
    if len(w.splitlines()) != 2:
        raise CaseError(f"expected two transfers, write-out {w!r}")
    log("curl GET / twice -> {}".format(" | ".join(w.splitlines())))
    log("transfer 0: " + check_page(os.path.join(workdir, "page0"), first))
    log("transfer 1: " + check_page(os.path.join(workdir, "page1"), second))
    if any(RESUMED_RE.search(l) for l in first):
        raise CaseError("transfer 0 resumed a session in a fresh curl process")
    resumed = [l for l in second if RESUMED_RE.search(l)]
    allowed = [l for l in second if EARLY_ALLOWED_RE.search(l)]
    verdict = [VERDICT_RE.search(l) for l in second if VERDICT_RE.search(l)]
    if not resumed or not allowed:
        raise CaseError(f"transfer 1 did not resume with early data (resumed {resumed!r}, early {allowed!r})")
    log("curl transfer 1: {}".format(resumed[0].split("* ", 1)[-1]))
    log("curl transfer 1: {}".format(allowed[0].split("* ", 1)[-1]))
    if not verdict:
        raise CaseError("curl reported no early data verdict for transfer 1")
    curl_accepted = verdict[0].group(1) is None and int(verdict[0].group(2)) > 0
    log(f"curl transfer 1: {verdict[0].group(0)}")
    flows = {f.addr[1]: f for f in relay.flows}
    if len(relay.flows) != 2 or local not in flows:
        raise CaseError("expected 2 flows, the second from curl port %d; saw ports %r"
                        % (local, sorted(flows)))
    secrets = read_keylog(keylog).get("SERVER_HANDSHAKE_TRAFFIC_SECRET", [])
    results = {}
    for f in relay.flows:
        server, client = packet_kinds(f.to_client), packet_kinds(f.to_server)
        suite, msgs, exts = server_handshake(f.to_client, secrets)
        results[f.addr[1]] = (client, msgs, exts)
        log("flow %d (curl port %d): curl sent %r, server sent %r, upstream refused %d; %s, "
            "handshake messages %r, EncryptedExtensions %r"
            % (f.index, f.addr[1], client, server, f.refused, suite, msgs, sorted(exts)))
    client, msgs, exts = results[local]
    if client.get("zrtt", 0) < 1:
        raise CaseError("curl sent no 0-RTT packets on the resumed connection")
    if HS_CERTIFICATE in msgs:
        raise CaseError("second connection was a full handshake (Certificate sent), not a resumption")
    if exts.get(EXT_ALPN, b"")[3:] != b"h3":
        raise CaseError(f"EncryptedExtensions ALPN {exts.get(EXT_ALPN)!r}, want h3")
    early = EXT_EARLY_DATA in exts
    log("resumed handshake: server {} early data (EncryptedExtensions {} early_data)".format("accepted" if early else "rejected", "with" if early else "without"))
    if reject:
        if early:
            raise CaseError("server accepted early data in zrtt-reject mode")
        if curl_accepted:
            log("curl's verdict says accepted: this curl cannot detect a rejection "
                "(ngtcp2_conn_tls_early_data_rejected is never called with OpenSSL)")
    else:
        if not early:
            raise CaseError("server did not accept early data (no early_data in EncryptedExtensions)")
        if not curl_accepted:
            raise CaseError(f"curl reports early data not accepted: {verdict[0].group(0)}")


def check_stats(mode, s):
    if mode == "retry":
        ok = s["retry_sent"] >= 2 and s["tokens_valid"] >= 2 and s["requests"] >= 2
        want = "retry_sent>=2 tokens_valid>=2 requests>=2"
    elif mode == "zrtt":
        ok = s["zrtt_accepted"] >= 1 and s["zrtt_packets"] >= 1 and s["requests"] >= 2
        want = "zrtt_accepted>=1 zrtt_packets>=1 requests>=2"
    else:
        ok = s["zrtt_rejected"] >= 1 and s["zrtt_accepted"] == 0 and s["requests"] >= 2
        want = "zrtt_rejected>=1 zrtt_accepted==0 requests>=2"
    if not ok:
        raise CaseError("guest stats {} do not satisfy {}".format(" ".join("%s=%d" % (k, s[k]) for k in STATS_KEYS), want))
    return want


def parse_stats(line):
    if not line.startswith("STATS"):
        raise CaseError(f"expected STATS line, got {line!r}")
    stats = {}
    for item in line.split()[1:]:
        key, sep, value = item.partition("=")
        if not sep or not value.isdigit():
            raise CaseError(f"bad STATS item {item!r}")
        stats[key] = int(value)
    missing = [k for k in STATS_KEYS if k not in stats]
    if missing:
        raise CaseError("STATS lacks {}".format(" ".join(missing)))
    return stats


def drive(mode, ctrl, deadline, h3_port):
    ctrl.sendall((f"MODE {mode}\n").encode())
    line = readline(ctrl, deadline)
    if line != "READY":
        raise CaseError(f"expected READY, got {line!r}")
    log(f"guest ready, mode {mode}")
    relay = Relay(h3_port)
    relay.start()
    try:
        with tempfile.TemporaryDirectory() as workdir:
            if mode == "retry":
                case_retry(relay, workdir)
            else:
                case_zrtt(relay, workdir, mode == "zrtt-reject")
    finally:
        relay.stop()
    ctrl.sendall(b"STATS\n")
    line = readline(ctrl, deadline)
    log("guest " + line)
    return check_stats(mode, parse_stats(line))


def session(a, deadline):
    lsock = listen("127.0.0.1", a.ctrl_port, backlog=1)
    ready(a.ctrl_port)
    guest = None
    if a.fake_guest:
        guest = subprocess.Popen([sys.executable, os.path.join(HERE, "quic_fake_guest.py"),
                                  str(a.ctrl_port), str(a.h3_port), str(a.seconds)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ok, summary = True, ""
    try:
        lsock.settimeout(deadline - time.monotonic())
        ctrl, peer = lsock.accept()
        log("guest connected from %s:%d" % peer)
        try:
            summary = drive(a.mode, ctrl, deadline, a.h3_port)
        except Exception:
            done(ctrl, False)
            raise
        done(ctrl, True)
        while True:
            ctrl.settimeout(max(0.1, deadline - time.monotonic()))
            if not ctrl.recv(4096):
                break
        ctrl.close()
    except (CaseError, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        log(f"FAIL {a.mode}: {e}")
        ok = False
    finally:
        lsock.close()
    if guest is not None:
        out, _ = guest.communicate(timeout=max(1, deadline - time.monotonic() + 5))
        sys.stdout.write(out.decode(errors="replace"))
        if guest.returncode != 0:
            if ok:
                log("FAIL %s: fake guest exited %d" % (a.mode, guest.returncode))
            ok = False
    return ok, summary


def main(argv):
    ap = argparse.ArgumentParser(prog="quic_cases.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", choices=MODES)
    ap.add_argument("ctrl_port", nargs="?", type=int)
    ap.add_argument("h3_port", nargs="?", type=int)
    ap.add_argument("--echo-port", type=int)
    ap.add_argument("--seconds", type=int, default=170)
    ap.add_argument("--fake-guest", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.mode is None or a.ctrl_port is None or a.h3_port is None:
        ap.error("MODE CTRL_PORT H3_PORT are required")
    deadline = time.monotonic() + a.seconds
    probe = with_echo_probe("127.0.0.1", a.echo_port, deadline) if a.echo_port \
        else contextlib.nullcontext()
    with probe as prober:
        ok, summary = session(a, deadline)
    if prober is not None and not prober.ok:
        if ok:
            log(f"FAIL {a.mode}: udp echo probe failed")
        ok = False
    if ok:
        log(f"ok {a.mode} (guest {summary})")
    return 0 if ok else 1


# -- self-test -------------------------------------------------------------------

def selftest():
    """RFC 9001 Appendix A vectors for the packet protection code, and a
    synthetic Handshake packet round trip through server_handshake()."""
    failures = []
    # A.1/A.3: server Initial keys and the protected server Initial packet.
    initial_salt = bytes.fromhex("38762cf7f55934b34d179ae6a4c80cadccbb7f0a")
    h = hmac.HMAC(initial_salt, hashes.SHA256())
    h.update(bytes.fromhex("8394c8f03e515708"))
    initial = h.finalize()
    if initial.hex() != "7db5df06e7a69e432496adedb00851923595221596ae2ae9fb8115c1e9ed0a44":
        failures.append("initial_secret")
    server_secret = hkdf_expand_label(initial, b"server in", 32, hashes.SHA256())
    if server_secret.hex() != "3c199828fd139efd216c155ad844cc81fb82fa8d7446fa7d78be803acdda951b":
        failures.append("server_initial_secret")
    keys = PacketKeys(server_secret, SUITES[32][0])
    if (keys.key.hex(), keys.iv.hex(), keys.hp.hex()) != (
            "cf3a5331653c364c88f0f379b6067e37", "0ac1493ca1905853b0bba03e",
            "c206b8d9b9f0f37644430b490eeaa314"):
        failures.append("server initial key/iv/hp")
    packet = bytes.fromhex(
        "cf000000010008f067a5502a4262b5004075c0d95a482cd0991cd25b0aac406a"
        "5816b6394100f37a1c69797554780bb38cc5a99f5ede4cf73c3ec2493a1839b3"
        "dbcba3f6ea46c5b7684df3548e7ddeb9c3bf9c73cc3f3bded74b562bfb19fb84"
        "022f8ef4cdd93795d77d06edbb7aaf2f58891850abbdca3d20398c276456cbc4"
        "2158407dd074ee")
    want = bytes.fromhex(
        "02000000000600405a020000560303eefce7f7b37ba1d1632e96677825ddf739"
        "88cfc79825df566dc5430b9a045a1200130100002e00330024001d00209d3c94"
        "0d89690b84d08a60993c144eca684d1081287c834d5311bcf32bb9da1a002b00"
        "020304")
    kinds = list(walk(packet))
    if [k[0] for k in kinds] != ["initial"] or kinds[0][3] != len(packet):
        failures.append(f"walk of the A.3 packet: {kinds!r}")
    else:
        pn, plain = keys.open(packet, kinds[0][2], -1)
        if pn != 1 or plain != want:
            failures.append("A.3 decryption: pn %d plaintext %s" % (pn, plain.hex()))
        frames = handshake_crypto_frames(plain)
        msgs = handshake_messages(assemble(frames))
        if [t for t, _ in msgs] != [2]:
            failures.append(f"A.3 CRYPTO stream: {msgs!r}")
    # A.5: ChaCha20-Poly1305 short header packet, packet number 654360564.
    secret = bytes.fromhex("9ac312a7f877468ebe69422748ad00a15443f18203a07d6060f688f30f21632b")
    chacha = PacketKeys(secret, SUITES[32][1])
    if chacha.hp.hex() != "25a282b9e82f06f21f488917a4fc8f1b73573685608597d0efcb076b0ab7a7a4":
        failures.append("A.5 hp key")
    pn, plain = chacha.open(bytes.fromhex("4cfe4189655e5cd55c41f69080575d7999c25a5bfb"), 1, 654360563)
    if (pn, plain) != (654360564, b"\x01"):
        failures.append("A.5 decryption: pn %d plaintext %s" % (pn, plain.hex()))
    # A Handshake packet sealed with AES-256-GCM (48-byte secret) carrying
    # EncryptedExtensions {ALPN h3, early_data} and Finished in two CRYPTO
    # frames out of order, opened with the right secret among others.
    hs_secret = bytes(range(48))
    seal = PacketKeys(hs_secret, SUITES[48][0])
    ee_body = (struct.pack("!H", 13) + struct.pack("!HH", EXT_ALPN, 5) + b"\x00\x03\x02h3"
               + struct.pack("!HH", EXT_EARLY_DATA, 0))
    stream = bytes([HS_ENCRYPTED_EXTENSIONS]) + len(ee_body).to_bytes(3, "big") + ee_body
    stream += bytes([20, 0, 0, 48]) + bytes(48)
    payload = (b"\x06" + bytes([0x40 | 0, 10]) + b"\x40" + bytes([len(stream) - 10]) + stream[10:]
               + b"\x02\x00\x00\x00\x00" + b"\x06\x00\x0a" + stream[:10] + b"\x00" * 4)
    pn = 0
    header = (bytes([0xE1]) + struct.pack("!I", 1) + b"\x08" + b"D" * 8 + b"\x08" + b"S" * 8)
    length = 2 + len(payload) + 16
    header += struct.pack("!H", 0x4000 | length) + struct.pack("!H", pn)
    pn_offset = len(header) - 2
    nonce = bytes(a ^ b for a, b in zip(seal.iv, pn.to_bytes(12, "big"), strict=True))
    sealed = bytearray(header + seal.aead.encrypt(nonce, payload, header))
    m = seal.mask(bytes(sealed[pn_offset + 4:pn_offset + 20]))
    sealed[0] ^= m[0] & 0x0F
    sealed[pn_offset] ^= m[1]
    sealed[pn_offset + 1] ^= m[2]
    try:
        suite, msgs, exts = server_handshake([bytes(sealed)], [bytes(32), bytes(48), hs_secret])
        if suite != "TLS_AES_256_GCM_SHA384" or msgs != [8, 20] or exts != {
                EXT_ALPN: b"\x00\x03\x02h3", EXT_EARLY_DATA: b""}:
            failures.append(f"synthetic Handshake: {suite!r} {msgs!r} {exts!r}")
    except CaseError as e:
        failures.append(f"synthetic Handshake: {e}")
    try:
        server_handshake([bytes(sealed)], [bytes(48)])
        failures.append("a wrong secret opened the synthetic Handshake packet")
    except CaseError:
        pass
    for line, good in (("STATS retry_sent=2 tokens_valid=2 zrtt_accepted=0 zrtt_rejected=0 "
                        "zrtt_packets=0 requests=2", True), ("STATS retry_sent=2", False),
                       ("STATS retry_sent=x", False)):
        try:
            check_stats("retry", parse_stats(line))
            if not good:
                failures.append(f"accepted {line!r}")
        except CaseError:
            if good:
                failures.append(f"rejected {line!r}")
    if failures:
        print("quic_cases: selftest FAIL " + "; ".join(failures), flush=True)
        return 1
    print("quic_cases: selftest ok", flush=True)
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main(sys.argv[1:]))
