#!/usr/bin/env python3
"""UDP reflector for two guest QUIC endpoints, on a QEMU socket netdev.

QEMU side: -netdev socket,id=n0,udp=127.0.0.1:LISTEN_PORT,localaddr=127.0.0.1:GUEST_PORT
(the relay receives the guest's Ethernet frames on LISTEN_PORT and sends
frames to GUEST_PORT).

Router: tools/netpeer.py's Peer (QEMU's user-network layout: guest
10.0.2.15, gateway 10.0.2.2, DNS 10.0.2.3): ARP for any address, DHCP (RFC
2131), DNS and SNTP answers, ICMP echo, and the same post-lease probing
(ICMP echo, UDP echo to port 7, "R0-END"), so the guest's network tests pass
as in the verify case net.  The reflector 10.0.3.2 is off-subnet and
reached through the gateway's MAC.

Reflector (--reflector, default 10.0.3.2): every IPv4/UDP datagram the
guest sends to REFLECTOR:D from guest:S comes back to the guest as from
REFLECTOR:S' to guest:D'.  With --server-port P (default 443):
  client datagram (D == P, S the client's real port Q):
      S' = map(Q) (Q until a rebinding), D' = P;
  server datagram (S == P, D a port the server saw):
      S' = P, D' = the client's real port behind D (D itself unless D is a
      rebound port); a datagram to a client port that has been rebound
      away is dropped (stale_port), as a NAT drops traffic to a binding it
      no longer has;
  other datagrams: S' = S, D' = D.
So a guest client on Q talks to a guest server on P through REFLECTOR:P,
and the server sees the client at REFLECTOR:map(Q).
  --rebind-after N  after the N-th client datagram, map(Q) = Q2 for the
                    client port Q of that datagram (one rebinding, RFC 9000
                    §9.3 NAT rebinding seen by the server); Q2 is
                    --rebind-port or the lowest port >= 40000 not seen yet.
  --ce-every N      every N-th reflected datagram whose IP ECN field is
                    ECT(0) or ECT(1) is delivered with CE (RFC 3168 §5);
                    Not-ECT datagrams are never marked.
The TOS byte is otherwise preserved; the IPv4 header checksum and the UDP
checksum (RFC 768, over the pseudo-header) are recomputed.  Datagrams with a
bad IPv4 or UDP checksum, IPv4 fragments and truncated datagrams are dropped
and counted.  Work per datagram is O(its length); state O(client ports).

Stats (--stats FILE, JSON, written on exit, SIGTERM or SIGINT; a shell must
`kill $pid; wait $pid` before reading it):
  {"reflector": "10.0.3.2", "server_port": 443, "ce_every": N, "rebind_after": N,
   "reflected":      {"to_server": n, "to_client": n, "other": n},
   "ecn_from_guest": {"to_server": {"not_ect": n, "ect1": n, "ect0": n, "ce": n},
                      "to_client": {...}, "other": {...}},
   "ce_marked":      {"to_server": n, "to_client": n, "other": n},
   "rebind":         null | {"old_port": Q, "new_port": Q2, "after": N},
   "dropped":        {"bad_ip_checksum": n, "bad_udp_checksum": n,
                      "fragment": n, "truncated": n, "stale_port": n},
   "client_ports":   [real client ports seen, sorted],
   "probes":         {"lease": bool, "icmp_echo_ok": bool, "udp_echo_ok": bool}}
"to_server" counts client datagrams (guest client -> guest server),
"to_client" server datagrams.  Log lines start with "quic_relay: "
("quic_relay: lease granted", "quic_relay: icmp echo ok",
"quic_relay: udp echo ok", "quic_relay: rebinding ...", "quic_relay: stats ...").

usage: quic_relay.py LISTEN_PORT GUEST_PORT [--reflector A] [--server-port P]
                     [--ce-every N] [--rebind-after N] [--rebind-port Q2]
                     [--stats FILE] [--seconds S]
       quic_relay.py --selftest
"""
import argparse
import ipaddress
import json
import os
import select
import signal
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from netpeer import DNS_IP, GUEST_IP, GW_IP, GW_MAC, Peer
from pkt import ETH_IP4, checksum, eth, ipv4, pseudo, udp

DIRS = ("to_server", "to_client", "other")
ECN = ("not_ect", "ect1", "ect0", "ce")
REBIND_BASE = 40000


class Terminated(Exception):
    pass


class Reflector:
    """Rewrites guest IPv4/UDP packets addressed to the reflector."""

    def __init__(self, reflector_ip, server_port, ce_every=0, rebind_after=0, rebind_port=None):
        self.ip = reflector_ip
        self.port = server_port
        self.ce_every = ce_every
        self.rebind_after = rebind_after
        self.rebind_port = rebind_port
        self.fwd = {}   # real client port -> port the server sees
        self.back = {}  # port the server sees -> real client port
        self.seen = {server_port}
        self.client_datagrams = 0
        self.ect_datagrams = 0
        self.rebind = None
        self.reflected = {d: 0 for d in DIRS}
        self.ecn = {d: {e: 0 for e in ECN} for d in DIRS}
        self.ce_marked = {d: 0 for d in DIRS}
        self.dropped = {k: 0 for k in ("bad_ip_checksum", "bad_udp_checksum", "fragment",
                                       "truncated", "stale_port")}
        self.client_ports = set()

    def wants(self, packet):
        return len(packet) >= 20 and packet[0] >> 4 == 4 and packet[9] == 17 and packet[16:20] == self.ip

    def reflect(self, packet):
        """IPv4 packet from the guest to the reflector -> the IPv4 packet to
        deliver to the guest, or None when it is dropped."""
        hlen = (packet[0] & 15) * 4
        if hlen < 20 or len(packet) < hlen + 8:
            self.dropped["truncated"] += 1
            return None
        total = struct.unpack("!H", packet[2:4])[0]
        if total < hlen + 8 or total > len(packet):
            self.dropped["truncated"] += 1
            return None
        if checksum(bytes(packet[:hlen])) != 0:
            self.dropped["bad_ip_checksum"] += 1
            return None
        if struct.unpack("!H", packet[6:8])[0] & 0x3FFF:
            self.dropped["fragment"] += 1
            return None
        guest, seg = packet[12:16], packet[hlen:total]
        sport, dport, ulen, uck = struct.unpack("!HHHH", seg[:8])
        if ulen < 8 or ulen > len(seg):
            self.dropped["truncated"] += 1
            return None
        seg = seg[:ulen]
        if uck and checksum(seg, pseudo(guest, self.ip, 17, ulen)) != 0:
            self.dropped["bad_udp_checksum"] += 1
            return None
        if dport == self.port:
            d = "to_server"
            self.client_ports.add(sport)
            out_sport, out_dport = self.fwd.get(sport, sport), dport
        elif sport == self.port:
            d = "to_client"
            if dport in self.fwd:
                self.dropped["stale_port"] += 1
                return None
            out_sport, out_dport = sport, self.back.get(dport, dport)
        else:
            d = "other"
            out_sport, out_dport = sport, dport
        self.seen.update((sport, dport))
        tos = packet[1]
        ecn = tos & 3
        self.ecn[d][ECN[ecn]] += 1
        if ecn in (1, 2) and self.ce_every:
            self.ect_datagrams += 1
            if self.ect_datagrams % self.ce_every == 0:
                tos |= 3
                self.ce_marked[d] += 1
        self.reflected[d] += 1
        if d == "to_server":
            self.client_datagrams += 1
            if self.rebind_after and self.rebind is None and self.client_datagrams == self.rebind_after:
                self.rebind_client(sport)
        header = bytearray(packet[:hlen])
        header[1] = tos
        header[10:12] = b"\x00\x00"
        header[12:16] = self.ip
        header[16:20] = guest
        header[10:12] = struct.pack("!H", checksum(bytes(header)))
        return bytes(header) + udp(self.ip, guest, out_sport, out_dport, bytes(seg[8:]))

    def rebind_client(self, port):
        new = self.rebind_port
        if new is None:
            new = REBIND_BASE
            while new in self.seen or new in self.back:
                new += 1
        self.fwd[port] = new
        self.back[new] = port
        self.seen.add(new)
        self.rebind = {"old_port": port, "new_port": new, "after": self.rebind_after}
        print("quic_relay: rebinding client port %d -> %d after %d client datagrams"
              % (port, new, self.rebind_after), flush=True)

    def stats(self):
        return {
            "reflector": socket.inet_ntoa(self.ip), "server_port": self.port,
            "ce_every": self.ce_every, "rebind_after": self.rebind_after,
            "reflected": self.reflected, "ecn_from_guest": self.ecn, "ce_marked": self.ce_marked,
            "rebind": self.rebind, "dropped": self.dropped,
            "client_ports": sorted(self.client_ports),
        }


class Relay(Peer):
    def __init__(self, send, reflector):
        super().__init__(send, "quic_relay")
        self.reflector = reflector

    def ip(self, frame):
        packet = frame[14:]
        if self.reflector.wants(packet):
            out = self.reflector.reflect(packet)
            if out is not None:
                self.send(eth(frame[6:12], GW_MAC, ETH_IP4, out))
            return
        super().ip(frame)

    def stats(self):
        s = self.reflector.stats()
        s["probes"] = {"lease": self.bound_at is not None, "icmp_echo_ok": self.icmp_reported,
                       "udp_echo_ok": self.udp_next == len(self.udp_sizes)}
        return s


def summary(s):
    r = s["rebind"]
    return ("reflected {}; ecn from guest {}; ce marked {}; rebind {}; dropped {}".format(" ".join("%s=%d" % kv for kv in s["reflected"].items()),
               " ".join("{}:{}".format(d, ",".join("%s=%d" % kv for kv in e.items()))
                        for d, e in s["ecn_from_guest"].items()),
               " ".join("%s=%d" % kv for kv in s["ce_marked"].items()),
               "%d->%d after %d" % (r["old_port"], r["new_port"], r["after"]) if r else "none",
               " ".join("%s=%d" % kv for kv in s["dropped"].items())))


def addr4(text):
    try:
        return ipaddress.IPv4Address(text).packed
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an IPv4 address: {text!r}") from None


def port(text):
    v = int(text)
    if not 1 <= v <= 65535:
        raise argparse.ArgumentTypeError("ports are 1-65535")
    return v


def count(text):
    v = int(text)
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def main(argv):
    ap = argparse.ArgumentParser(prog="quic_relay.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listen_port", nargs="?", type=port)
    ap.add_argument("guest_port", nargs="?", type=port)
    ap.add_argument("--reflector", type=addr4, default=addr4("10.0.3.2"))
    ap.add_argument("--server-port", type=port, default=443)
    ap.add_argument("--ce-every", type=count, default=0)
    ap.add_argument("--rebind-after", type=count, default=0)
    ap.add_argument("--rebind-port", type=port)
    ap.add_argument("--stats")
    ap.add_argument("--seconds", type=count, default=600)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.listen_port is None or a.guest_port is None:
        ap.error("LISTEN_PORT and GUEST_PORT are required")
    if a.reflector in (GUEST_IP, GW_IP, DNS_IP):
        ap.error("the reflector address must differ from the guest, gateway and DNS addresses")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", a.listen_port))
    ready(a.listen_port)
    reflector = Reflector(a.reflector, a.server_port, a.ce_every, a.rebind_after, a.rebind_port)
    guest = ("127.0.0.1", a.guest_port)
    relay = Relay(lambda frame: sock.sendto(frame, guest), reflector)

    def terminate(signum, _frame):
        raise Terminated(signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    print("quic_relay: reflector %s port %d (guest %s, gateway %s, dns %s), ce every %d, "
          "rebind after %d" % (socket.inet_ntoa(a.reflector), a.server_port,
                               socket.inet_ntoa(GUEST_IP), socket.inet_ntoa(GW_IP),
                               socket.inet_ntoa(DNS_IP), a.ce_every, a.rebind_after), flush=True)
    deadline = time.monotonic() + a.seconds
    try:
        while time.monotonic() < deadline:
            readable, _, _ = select.select([sock], [], [], 0.1)
            if readable:
                frame, _ = sock.recvfrom(65536)
                relay.handle(frame)
            relay.probe(time.monotonic())
        print("quic_relay: lifetime over", flush=True)
    except Terminated as e:
        print("quic_relay: terminated by signal %d" % e.args[0], flush=True)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        s = relay.stats()
        print("quic_relay: stats " + summary(s), flush=True)
        if a.stats:
            tmp = a.stats + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(s, fh, indent=1, sort_keys=True)
            os.replace(tmp, a.stats)
    return 0


# -- self-test -------------------------------------------------------------------

class FakeSock:
    def __init__(self):
        self.sent = []

    def sendto(self, data, addr):
        self.sent.append(data)


def selftest():
    failures = []
    G, R, _GW = bytes([10, 0, 2, 15]), bytes([10, 0, 3, 2]), bytes([10, 0, 2, 2])
    guest_mac = bytes.fromhex("525400123456")

    def dgram(sport, dport, data, ecn=0, src=G, dst=R):
        return ipv4(src, dst, 17, udp(src, dst, sport, dport, data), tos=ecn)

    def check(out, src, dst, sport, dport, data, ecn, what):
        if out is None:
            failures.append(f"{what}: dropped")
            return
        if checksum(out[:20]) != 0:
            failures.append(f"{what}: IPv4 checksum")
        ulen = struct.unpack("!H", out[24:26])[0]
        if checksum(out[20:20 + ulen], pseudo(out[12:16], out[16:20], 17, ulen)) != 0:
            failures.append(f"{what}: UDP checksum")
        got = (out[12:16], out[16:20], struct.unpack("!HH", out[20:24]), out[28:], out[1] & 3)
        want = (src, dst, (sport, dport), data, ecn)
        if got != want:
            failures.append(f"{what}: got {got!r} want {want!r}")

    # Identity reflection keeps ECN and data; checksums are valid.
    r = Reflector(R, 443)
    check(r.reflect(dgram(50000, 443, b"client hello", ecn=2)), R, G, 50000, 443, b"client hello", 2,
          "identity client")
    check(r.reflect(dgram(443, 50000, b"server hello", ecn=1)), R, G, 443, 50000, b"server hello", 1,
          "identity server")
    check(r.reflect(dgram(7000, 7001, b"x", ecn=0)), R, G, 7000, 7001, b"x", 0, "identity other")
    # CE on every 2nd ECT datagram, never on Not-ECT.
    r = Reflector(R, 443, ce_every=2)
    marks = []
    for k, ecn in enumerate((2, 0, 2, 1, 0, 1, 2, 2)):
        out = r.reflect(dgram(50000 if k % 2 else 443, 443 if k % 2 else 50000, bytes([k]), ecn=ecn))
        marks.append(out[1] & 3)
        if checksum(out[:20]) != 0:
            failures.append("ce: IPv4 checksum")
    if marks != [2, 0, 3, 1, 0, 3, 2, 3]:
        failures.append(f"ce marks {marks!r}")
    if r.ce_marked != {"to_server": 2, "to_client": 1, "other": 0} or \
            r.ecn["to_server"] != {"not_ect": 1, "ect1": 2, "ect0": 1, "ce": 0}:
        failures.append(f"ce stats {r.ce_marked!r} {r.ecn!r}")
    # Rebinding after 3 client datagrams: the server sees 40000 from then on,
    # its replies to 40000 reach the client's port, replies to 50000 drop.
    r = Reflector(R, 443, rebind_after=3)
    for k in range(3):
        check(r.reflect(dgram(50000, 443, b"c%d" % k)), R, G, 50000, 443, b"c%d" % k, 0, "pre-rebind")
    if r.rebind != {"old_port": 50000, "new_port": 40000, "after": 3}:
        failures.append(f"rebind {r.rebind!r}")
    check(r.reflect(dgram(50000, 443, b"c3")), R, G, 40000, 443, b"c3", 0, "client after rebind")
    check(r.reflect(dgram(443, 40000, b"s0")), R, G, 443, 50000, b"s0", 0, "server to new port")
    check(r.reflect(dgram(50001, 443, b"other client")), R, G, 50001, 443, b"other client", 0,
          "second client unaffected")
    if r.reflect(dgram(443, 50000, b"stale")) is not None or r.dropped["stale_port"] != 1:
        failures.append("stale port not dropped")
    if Reflector(R, 443, rebind_after=1, rebind_port=50001).reflect(dgram(50000, 443, b"a")) is None:
        failures.append("explicit rebind port")
    # Drops: bad UDP checksum, bad IPv4 checksum, fragment, truncation.
    r = Reflector(R, 443)
    bad = bytearray(dgram(50000, 443, b"payload"))
    bad[-1] ^= 1
    frag = bytearray(dgram(50000, 443, b"frag"))
    frag[6:8] = b"\x20\x00"
    frag[10:12] = b"\x00\x00"
    frag[10:12] = struct.pack("!H", checksum(bytes(frag[:20])))
    badip = bytearray(dgram(50000, 443, b"ip"))
    badip[8] ^= 1
    for p in (bytes(bad), bytes(frag), bytes(badip), dgram(50000, 443, b"cut")[:30]):
        if r.reflect(p) is not None:
            failures.append("accepted a broken datagram")
    if r.dropped != {"bad_ip_checksum": 1, "bad_udp_checksum": 1, "fragment": 1, "truncated": 1,
                     "stale_port": 0}:
        failures.append(f"drop counts {r.dropped!r}")
    nock = bytearray(dgram(50000, 443, b"zero checksum"))
    nock[26:28] = b"\x00\x00"
    check(r.reflect(bytes(nock)), R, G, 50000, 443, b"zero checksum", 0, "UDP checksum 0 accepted")
    # Frame level: reflection, ARP for the reflector, DNS still answered.
    sock = FakeSock()
    relay = Relay(lambda frame: sock.sendto(frame, ("127.0.0.1", 1)), Reflector(R, 443, ce_every=1))
    relay.handle(GW_MAC + guest_mac + b"\x08\x00" + dgram(50000, 443, b"q", ecn=2))
    if len(sock.sent) != 1 or sock.sent[0][:12] != guest_mac + GW_MAC:
        failures.append(f"frame reflection {sock.sent!r}")
    else:
        check(sock.sent[0][14:14 + struct.unpack("!H", sock.sent[0][16:18])[0]], R, G, 50000, 443, b"q",
              3, "frame reflection")
    arp = b"\x00\x01\x08\x00\x06\x04\x00\x01" + guest_mac + G + bytes(6) + R
    relay.handle(b"\xff" * 6 + guest_mac + b"\x08\x06" + arp)
    if len(sock.sent) != 2 or sock.sent[1][14 + 14:14 + 18] != R or sock.sent[1][14 + 8:14 + 14] != GW_MAC:
        failures.append("ARP for the reflector")
    query = struct.pack("!HHHHHH", 7, 0x0100, 1, 0, 0, 0) + b"\x07example\x03com\x00" + struct.pack("!HH", 1, 1)
    relay.handle(GW_MAC + guest_mac + b"\x08\x00"
                 + ipv4(G, bytes([10, 0, 2, 3]), 17, udp(G, bytes([10, 0, 2, 3]), 40000, 53, query)))
    if len(sock.sent) != 3 or sock.sent[2][14 + 12:14 + 16] != bytes([10, 0, 2, 3]):
        failures.append("DNS answer")
    st = relay.stats()
    if st["reflected"]["to_server"] != 1 or st["ce_marked"]["to_server"] != 1 or st["probes"]["lease"]:
        failures.append(f"relay stats {st!r}")
    json.dumps(st)
    if failures:
        print("quic_relay: selftest FAIL " + "; ".join(failures), flush=True)
        return 1
    print("quic_relay: selftest ok", flush=True)
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main(sys.argv[1:]))
