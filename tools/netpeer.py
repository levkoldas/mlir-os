"""A user-mode-network peer for the guest's network tests (library).

Peer plays QEMU's user network on an Ethernet link it is given as a
`send(frame)` function and fed with `handle(frame)`; it answers, as
10.0.2.2 (gateway, DHCP and NTP server) and 10.0.2.3 (DNS server):
  ARP requests for any address;
  DHCP DISCOVER/REQUEST (RFC 2131) with 10.0.2.15/24, router 10.0.2.2,
    DNS 10.0.2.3, NTP 10.0.2.2 (option 42) and an 8-second lease (T1 4 s,
    T2 7 s) so that the guest renews during a test run;
  ICMP echo requests;
  DNS queries (dns_reply): example.test has A 198.51.100.80 and AAAA
    2001:db8::80; names under .invalid (RFC 6761) are NXDOMAIN;
    edns.test has A 10.0.2.2 only for a query carrying an EDNS(0) OPT
    record advertising a 1232-byte UDP payload (else REFUSED); many.tc.test
    has 12 A records 10.0.3.1..12, sent with TC set and no records over UDP
    (RFC 7766 §5: ask again over TCP) and in full over TCP; he.test has
    AAAA 2001:db8::1 (unreachable) and A 10.0.2.2 (Happy Eyeballs); any
    other name has A 10.0.2.2; other query types get an empty NOERROR
    answer.  A query with an OPT record gets one back (RFC 6891 §7);
  SNTP (mode 3) queries with the host's time (stratum 2, ntp_reply).
Once the guest holds its lease, probe(now) (now = time.monotonic()) probes
the guest: three ICMP echo requests with a 56-byte payload whose replies
must match ("icmp echo ok"), then UDP datagrams of 1, 56, 512 and 1400
bytes to port 7 that must come back unchanged ("udp echo ok"); finally
"R0-END", repeated until the guest answers "R0-END-ACK", ends the guest's
echo service.  Result lines are printed as "<name>: ...".  Subclasses see
every other IPv4 packet through ip_other().

Behind QEMU's user network the same DNS and SNTP answers come from
  netpeer.py serve --dns PORT --ntp PORT [--dot PORT] [--he PORT]
which serves on 127.0.0.1 (the guest reaches it as the gateway 10.0.2.2):
DNS on UDP and TCP (RFC 1035 §4.2.2 length-prefixed messages) on the dns
port, SNTP on UDP, with --dot DNS over TLS (RFC 7858; TLS 1.3, a
self-signed P-256 certificate for CN=dot.test made with openssl at start)
and with --he a TCP service that sends "R0-HE\n" and closes (the Happy
Eyeballs target).  It prints READY once everything listens, "dns dot
handshake ok" per completed TLS handshake and "dns tcp queries N" / "dns
dot queries N" lines as stream queries are answered.  Queries a client
pipelines (RFC 7766 §6.2.1.1: several sent before the first answer) are
read together and answered in reverse order, which the client must match
by ID; such a batch prints "dns <kind> batch N".

Users: tools/slirp_responder.py (socket netdev), tools/tap_relay.py (the
non-TCP traffic of the netns TCP cases), tools/vhost/net_backend.py
(vhost-user network device) and tools/quic_relay.py (UDP reflector for the
quic-ecn and quic-migrate cases).
"""
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pkt import checksum, eth, ipv4, udp

GW_MAC = bytes.fromhex("52550a000202")
GW_IP = bytes([10, 0, 2, 2])
DNS_IP = bytes([10, 0, 2, 3])
GUEST_IP = bytes([10, 0, 2, 15])
BCAST_IP = bytes([255, 255, 255, 255])
NTP_EPOCH = 2208988800


EXAMPLE_A = bytes([198, 51, 100, 80])
EXAMPLE_AAAA = bytes.fromhex("20010db8000000000000000000000080")
HE_AAAA = bytes.fromhex("20010db8000000000000000000000001")


def _opt(query, i):
    """The EDNS(0) OPT UDP payload size of a query's additional section
    (after the question ending at i), None without one."""
    arcount = struct.unpack("!H", query[10:12])[0]
    if arcount < 1 or i + 11 > len(query) or query[i] != 0:
        return None
    rtype, size = struct.unpack("!HH", query[i + 1:i + 5])
    return size if rtype == 41 else None


def dns_reply(query, tcp=False):
    """The answer to one DNS query message (RFC 1035 §4), None to drop it;
    tcp: the query came over a stream (no truncation)."""
    if len(query) < 17 or struct.unpack("!H", query[4:6])[0] != 1:
        return None
    i, labels = 12, []
    while i < len(query) and query[i] != 0:
        labels.append(query[i + 1:i + 1 + query[i]].decode("ascii", "replace").lower())
        i += 1 + query[i]
    if i + 5 > len(query):
        return None
    qtype, qclass = struct.unpack("!HH", query[i + 1:i + 5])
    question = query[12:i + 5]
    udp_size = _opt(query, i + 5)
    flags, answers, count = 0x8180, b"", 0

    def a(ip):
        return struct.pack("!HHHIH", 0xC00C, 1, 1, 60, 4) + bytes(ip)

    def aaaa(ip):
        return struct.pack("!HHHIH", 0xC00C, 28, 1, 60, 16) + ip
    if labels and labels[-1] == "invalid":
        flags |= 3
    elif qclass == 1 and labels == ["example", "test"]:
        if qtype == 1:
            answers, count = a(EXAMPLE_A), 1
        elif qtype == 28:
            answers, count = aaaa(EXAMPLE_AAAA), 1
    elif qclass == 1 and labels == ["edns", "test"]:
        if udp_size != 1232:
            flags |= 5
        elif qtype == 1:
            answers, count = a(GW_IP), 1
    elif qclass == 1 and labels == ["many", "tc", "test"]:
        if not tcp:
            flags |= 0x0200
        elif qtype == 1:
            answers = b"".join(a([10, 0, 3, k]) for k in range(1, 13))
            count = 12
    elif qclass == 1 and labels == ["nocase", "test"]:
        # A server that does not preserve the question's letter case
        # (DNS 0x20 fallback): the reply names it in lower case.
        j, raw = 12, []
        while query[j]:
            raw.append(query[j + 1:j + 1 + query[j]].decode("ascii", "replace"))
            j += 1 + query[j]
        print(f"dns nocase.test: question {'.'.join(raw)}", flush=True)
        question = query[12:i + 1].lower() + query[i + 1:i + 5]
        if qtype == 1:
            answers, count = a(GW_IP), 1
    elif qclass == 1 and labels == ["he", "test"]:
        if qtype == 1:
            answers, count = a(GW_IP), 1
        elif qtype == 28:
            answers, count = aaaa(HE_AAAA), 1
    elif qtype == 1 and qclass == 1:
        answers, count = a(GW_IP), 1
    opt = b"\x00" + struct.pack("!HHIH", 41, 1232, 0, 0) if udp_size is not None else b""
    header = query[0:2] + struct.pack("!HHHHH", flags, 1, count, 0, 1 if opt else 0)
    return header + question + answers + opt


def ntp_reply(query):
    """The SNTP server reply (RFC 4330 §5) to a mode-3 query, else None."""
    if len(query) < 48 or query[0] & 7 != 3:
        return None
    # SNTP serves wall-clock time (RFC 4330 §5): time.time() on purpose.
    now = time.time() + NTP_EPOCH
    ts = struct.pack("!II", int(now), int((now % 1) * 2**32))
    return bytes([0x24, 2, query[2], 0xEC]) + bytes(8) + b"LOCL" + ts + query[40:48] + ts + ts


class Peer:
    def __init__(self, send, name):
        self.send = send
        self.name = name
        self.guest_mac = None
        self.bound_at = None
        self.icmp_ok = 0
        self.icmp_seq = 0
        self.udp_sizes = [1, 56, 512, 1400]
        self.udp_next = 0
        self.udp_sent_at = 0.0
        self.end_acked = False
        self.icmp_sent_at = 0.0
        self.icmp_reported = False

    def send_ip(self, dst_mac, src, dst, proto, payload):
        self.send(eth(dst_mac, GW_MAC, 0x0800, ipv4(src, dst, proto, payload)))

    # -- requests from the guest -------------------------------------------

    def arp(self, frame):
        arp = frame[14:]
        if len(arp) < 28 or arp[6:8] != b"\x00\x01":
            return
        sha, spa, tpa = arp[8:14], arp[14:18], arp[24:28]
        if tpa == spa or tpa == GUEST_IP:
            return
        reply = b"\x00\x01\x08\x00\x06\x04\x00\x02" + GW_MAC + tpa + sha + spa
        self.send(eth(sha, GW_MAC, 0x0806, reply))

    def dhcp(self, src_mac, msg):
        if len(msg) < 240 or msg[0] != 1 or msg[236:240] != b"\x63\x82\x53\x63":
            return
        opts, i = {}, 240
        while i < len(msg) and msg[i] != 255:
            if msg[i] == 0:
                i += 1
                continue
            if i + 1 >= len(msg):
                return
            opts[msg[i]] = msg[i + 2:i + 2 + msg[i + 1]]
            i += 2 + msg[i + 1]
        kind = opts.get(53, b"\x00")[0]
        if kind == 1:
            answer = 2
        elif kind == 3:
            requested = opts.get(50, msg[12:16])
            answer = 5 if requested == GUEST_IP else 6
        else:
            return
        self.guest_mac = msg[28:34]
        reply = bytearray(240)
        reply[0:4] = b"\x02\x01\x06\x00"
        reply[4:8] = msg[4:8]
        reply[10:12] = msg[10:12]
        reply[12:16] = msg[12:16]
        if answer != 6:
            reply[16:20] = GUEST_IP
        reply[20:24] = GW_IP
        reply[28:44] = msg[28:44]
        reply[236:240] = b"\x63\x82\x53\x63"
        out = bytes(reply) + bytes([53, 1, answer, 54, 4]) + GW_IP
        if answer != 6:
            out += bytes([1, 4, 255, 255, 255, 0, 3, 4]) + GW_IP + bytes([6, 4]) + DNS_IP
            out += bytes([42, 4]) + GW_IP
            out += struct.pack("!BBI", 51, 4, 8) + struct.pack("!BBI", 58, 4, 4)
            out += struct.pack("!BBI", 59, 4, 7)
        out += b"\xff"
        out = out.ljust(300, b"\x00")
        broadcast = msg[12:16] == b"\x00\x00\x00\x00"
        dst_ip = BCAST_IP if broadcast else msg[12:16]
        dst_mac = b"\xff" * 6 if broadcast else src_mac
        self.send_ip(dst_mac, GW_IP, dst_ip, 17, udp(GW_IP, dst_ip, 67, 68, out))
        if answer == 5 and self.bound_at is None:
            self.bound_at = time.monotonic()
            print(f"{self.name}: lease granted", flush=True)

    def dns(self, src_mac, src_ip, sport, query):
        reply = dns_reply(query)
        if reply is not None:
            self.send_ip(src_mac, DNS_IP, src_ip, 17, udp(DNS_IP, src_ip, 53, sport, reply))

    def ntp(self, src_mac, src_ip, dst_ip, sport, query):
        reply = ntp_reply(query)
        if reply is not None:
            self.send_ip(src_mac, dst_ip, src_ip, 17, udp(dst_ip, src_ip, 123, sport, reply))

    def ip(self, frame):
        packet = frame[14:]
        if len(packet) < 20 or packet[0] >> 4 != 4:
            return
        hlen = (packet[0] & 15) * 4
        total = struct.unpack("!H", packet[2:4])[0]
        src, dst, proto = packet[12:16], packet[16:20], packet[9]
        payload = packet[hlen:total]
        src_mac = frame[6:12]
        if proto == 1 and len(payload) >= 8:
            if payload[0] == 8:
                reply = bytearray(payload)
                reply[0] = 0
                reply[2:4] = b"\x00\x00"
                reply[2:4] = struct.pack("!H", checksum(bytes(reply)))
                self.send_ip(src_mac, dst, src, 1, bytes(reply))
            elif payload[0] == 0 and payload[4:6] == b"\x77\x77":
                if payload[8:] == bytes(range(56)) and checksum(payload) == 0:
                    self.icmp_ok += 1
            return
        if proto != 17 or len(payload) < 8:
            self.ip_other(src_mac, packet[:hlen], proto, payload)
            return
        sport, dport, length = struct.unpack("!HHH", payload[0:6])
        data = payload[8:length]
        if dport == 67:
            self.dhcp(src_mac, data)
        elif dport == 53:
            self.dns(src_mac, src, sport, data)
        elif dport == 123:
            self.ntp(src_mac, src, dst, sport, data)
        elif sport == 7 and dport == 5555 and data == b"R0-END-ACK":
            self.end_acked = True
        elif sport == 7 and dport == 5555 and self.udp_next < len(self.udp_sizes):
            if data == self.probe_payload(self.udp_sizes[self.udp_next]):
                self.udp_next += 1
                self.udp_sent_at = 0.0
                if self.udp_next == len(self.udp_sizes):
                    print(f"{self.name}: udp echo ok", flush=True)

    def ip_other(self, src_mac, header, proto, payload):
        """IPv4 packets other than ICMP and UDP (header without payload)."""

    def handle(self, frame):
        if len(frame) < 14:
            return
        ethertype = struct.unpack("!H", frame[12:14])[0]
        if ethertype == 0x0806:
            self.arp(frame)
        elif ethertype == 0x0800:
            self.ip(frame)

    # -- probes toward the guest -------------------------------------------

    @staticmethod
    def probe_payload(size):
        return bytes((i * 31 + size) & 255 for i in range(size))

    def probe(self, now):
        if self.bound_at is None or self.guest_mac is None or now - self.bound_at < 1.0:
            return
        if self.icmp_ok < 3:
            if now - self.icmp_sent_at >= 0.5:
                self.icmp_seq += 1
                msg = bytearray(struct.pack("!BBHHH", 8, 0, 0, 0x7777, self.icmp_seq) + bytes(range(56)))
                msg[2:4] = struct.pack("!H", checksum(bytes(msg)))
                self.send_ip(self.guest_mac, GW_IP, GUEST_IP, 1, bytes(msg))
                self.icmp_sent_at = now
            return
        if not self.icmp_reported:
            print(f"{self.name}: icmp echo ok", flush=True)
            self.icmp_reported = True
        if self.udp_next < len(self.udp_sizes):
            if now - self.udp_sent_at >= 0.5:
                data = self.probe_payload(self.udp_sizes[self.udp_next])
                self.send_ip(self.guest_mac, GW_IP, GUEST_IP, 17, udp(GW_IP, GUEST_IP, 5555, 7, data))
                self.udp_sent_at = now
            return
        if not self.end_acked and now - self.udp_sent_at >= 0.5:
            self.send_ip(self.guest_mac, GW_IP, GUEST_IP, 17, udp(GW_IP, GUEST_IP, 5555, 7, b"R0-END"))
            self.udp_sent_at = now


def _recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        b = conn.recv(n - len(buf))
        if not b:
            return None
        buf += b
    return buf


def _readable(conn):
    """Whether more of the client's stream is already there (TLS records
    the SSL object holds, or bytes on the socket within 50 ms)."""
    import select
    if hasattr(conn, "pending") and conn.pending():
        return True
    return bool(select.select([conn], [], [], 0.05)[0])


def _dns_stream(conn, name, counts):
    """Length-prefixed DNS over one TCP or TLS connection (RFC 1035
    §4.2.2, RFC 7858 §3.3) until the client closes it.  The queries that
    arrive together are answered last first (RFC 7766 §7 lets a server
    reorder pipelined answers)."""
    try:
        conn.settimeout(30)
        closed = False
        while not closed:
            batch = []
            while not closed and (not batch or _readable(conn)):
                head = _recv_exact(conn, 2)
                msg = None if head is None else _recv_exact(conn, struct.unpack("!H", head)[0])
                if msg is None:
                    closed = True
                else:
                    batch.append(msg)
            if len(batch) > 1:
                print(f"dns {name} batch {len(batch)}", flush=True)
            for msg in reversed(batch):
                reply = dns_reply(msg, tcp=True)
                if reply is None:
                    closed = True
                    break
                conn.sendall(struct.pack("!H", len(reply)) + reply)
                counts[name] += 1
                print(f"dns {name} queries {counts[name]}", flush=True)
    except (TimeoutError, OSError) as e:
        print(f"dns {name}: {e}", flush=True)
    finally:
        conn.close()


def _he_service(conn):
    try:
        conn.sendall(b"R0-HE\n")
    finally:
        conn.close()


def _tls_context(workdir):
    """A TLS 1.3 server context with a fresh self-signed P-256 certificate
    for CN=dot.test (openssl req)."""
    import ssl
    import subprocess
    key, cert = os.path.join(workdir, "dot.key"), os.path.join(workdir, "dot.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
                    "ec_paramgen_curve:P-256", "-nodes", "-days", "2", "-subj",
                    "/CN=dot.test", "-addext", "subjectAltName=DNS:dot.test",
                    "-keyout", key, "-out", cert], check=True, capture_output=True)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(cert, key)
    return ctx


def serve(dns_port, ntp_port, dot_port=None, he_port=None):
    """DNS (UDP and TCP), SNTP, optionally DoT and the Happy Eyeballs TCP
    service on 127.0.0.1 until killed (QEMU user network)."""
    import select
    import socket
    import tempfile
    import threading
    from hostpeer import listen, ready
    udp = {}
    for port, answer in ((dns_port, dns_reply), (ntp_port, ntp_reply)):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", port))
        udp[s] = answer
    streams = {listen("127.0.0.1", dns_port, backlog=16): ("tcp", None)}
    if dot_port is not None:
        workdir = tempfile.mkdtemp(prefix="netpeer-dot-")
        streams[listen("127.0.0.1", dot_port, backlog=16)] = ("dot", _tls_context(workdir))
    if he_port is not None:
        streams[listen("127.0.0.1", he_port, backlog=16)] = ("he", None)
    counts = {"tcp": 0, "dot": 0}
    ready(*[p for p in (dns_port, ntp_port, dot_port, he_port) if p is not None])
    while True:
        readable, _, _ = select.select(list(udp) + list(streams), [], [])
        for s in readable:
            if s in udp:
                msg, peer = s.recvfrom(4096)
                reply = udp[s](msg)
                if reply is not None:
                    s.sendto(reply, peer)
                continue
            kind, ctx = streams[s]
            conn, _ = s.accept()
            if kind == "he":
                threading.Thread(target=_he_service, args=(conn,), daemon=True).start()
                continue

            def run(conn=conn, kind=kind, ctx=ctx):
                if ctx is not None:
                    try:
                        conn.settimeout(30)
                        conn = ctx.wrap_socket(conn, server_side=True)
                        print(f"dns {kind} handshake ok", flush=True)
                    except OSError as e:
                        print(f"dns {kind}: handshake failed: {e}", flush=True)
                        conn.close()
                        return
                _dns_stream(conn, kind, counts)
            threading.Thread(target=run, daemon=True).start()


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    import argparse
    ap = argparse.ArgumentParser(description="DNS / SNTP / DoT host servers")
    ap.add_argument("mode", choices=("serve",))
    ap.add_argument("--dns", type=int, required=True)
    ap.add_argument("--ntp", type=int, required=True)
    ap.add_argument("--dot", type=int)
    ap.add_argument("--he", type=int)
    a = ap.parse_args()
    serve(a.dns, a.ntp, a.dot, a.he)
