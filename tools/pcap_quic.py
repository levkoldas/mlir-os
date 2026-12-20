#!/usr/bin/env python3
"""Assert observations about QUIC v1 traffic in a QEMU filter-dump capture.

Input: a classic pcap (any byte order, microsecond or nanosecond
timestamps, link type 1 = Ethernet) as written by
`-object filter-dump,id=f0,netdev=n0,file=X.pcap`; it holds both
directions of the netdev.  VLAN tags (802.1Q) are skipped.

A UDP datagram over IPv4 or IPv6 is a QUIC datagram when its source or
destination port is the server port (--server-port, default 443).  Its
direction is "from-guest" when the IP source is a guest address and
"to-guest" when the IP destination is one (--guest, repeatable, default
10.0.2.15, the address QEMU's user network leases).  Datagrams that
involve no guest address are ignored.  Non-first IP fragments are counted
(ip-fragments) and skipped; a first fragment is parsed as far as it goes.

Every datagram is walked packet by packet (RFC 9000 §12.2 coalescing):
  long header (RFC 9000 §17.2): version 1 only; type 0 Initial (token
    length + token, §17.2.2), 1 0-RTT (§17.2.3), 2 Handshake (§17.2.4)
    carry a Length field that bounds the packet; 3 Retry (§17.2.5) runs to
    the end of the datagram.  Version 0 is Version Negotiation (§17.2.1),
    any other version is counted as other-version; both end the walk.
  short header (RFC 9000 §17.3): runs to the end of the datagram.  With
    --dcid-len N its first N bytes after the first byte are the
    Destination Connection ID; the distinct values are counted.  A byte
    with the fixed bit (0x40) clear after a coalesced long-header packet
    is trailing data (counted as trailing), not a packet; at offset 0 the
    fixed bit may be greased (RFC 9287) and the packet counts as short.
  A long header whose fields run past the datagram counts as malformed.
The IP ECN field (RFC 3168 §5: IPv4 TOS & 3, IPv6 Traffic Class & 3) of
every QUIC datagram is counted as notect/ect1/ect0/ce.

Metrics (DIR is from-guest or to-guest):
  datagrams-DIR, initial-DIR, zrtt-DIR, handshake-DIR, retry-DIR,
  short-DIR, vn-DIR, other-version-DIR, malformed-DIR, trailing-DIR,
  notect-DIR, ect1-DIR, ect0-DIR, ce-DIR, dcids-DIR (needs --dcid-len),
  client-ports       distinct source ports of guest datagrams sent to the
                     server port (the guest client's local ports),
  client-ports-seen  distinct source ports of datagrams delivered to the
                     guest's server port (the client addresses the guest
                     server sees, e.g. after a NAT rebinding),
  ip-fragments       non-first IP fragments skipped.
A CHECK is METRIC OP N with OP one of >= <= == != > <, given as a
positional argument after PCAP or with --expect (repeatable); quote it in a
shell (--expect 'retry-from-guest>=1'), where > and < are redirections.

Prints "pcap_quic: metrics ..." (the non-zero metrics), the port and DCID
sets, then "pcap_quic: ok <checks>" and exits 0, or "pcap_quic: FAIL
<reason>" and exits 1 (2 on a usage error).  Work is O(bytes in the
capture); memory O(distinct ports + DCIDs).

usage: pcap_quic.py PCAP [CHECK...] [--expect CHECK]... [--guest IP]...
                    [--server-port P] [--dcid-len N]
       pcap_quic.py --selftest
"""
import argparse
import ipaddress
import operator
import os
import re
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkt

DIRS = ("from-guest", "to-guest")
LONG_TYPES = ("initial", "zrtt", "handshake", "retry")
ECN_NAMES = ("notect", "ect1", "ect0", "ce")
PER_DIR = ("datagrams",) + LONG_TYPES + ("short", "vn", "other-version", "malformed",
                                         "trailing") + ECN_NAMES + ("dcids",)
OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq, "!=": operator.ne,
       ">": operator.gt, "<": operator.lt}
CHECK_RE = re.compile(r"^\s*([a-z0-9-]+)\s*(>=|<=|==|!=|>|<)\s*(\d+)\s*$")


class PcapError(Exception):
    pass


def pcap_frames(data):
    """Yield the captured bytes of every record of a classic pcap file."""
    if len(data) < 24:
        raise PcapError("file too short for a pcap header (%d bytes)" % len(data))
    magic = data[:4]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
        endian = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        endian = ">"
    else:
        raise PcapError(f"not a classic pcap file (magic {magic.hex()})")
    linktype = struct.unpack(endian + "I", data[20:24])[0] & 0x0FFFFFFF
    if linktype != 1:
        raise PcapError("link type %d, want 1 (Ethernet)" % linktype)
    i = 24
    while i < len(data):
        if i + 16 > len(data):
            raise PcapError("truncated record header at offset %d" % i)
        incl = struct.unpack(endian + "I", data[i + 8:i + 12])[0]
        if i + 16 + incl > len(data):
            raise PcapError("truncated record at offset %d (%d bytes captured)" % (i, incl))
        yield data[i + 16:i + 16 + incl]
        i += 16 + incl


def varint(buf, i):
    """RFC 9000 §16 variable-length integer at buf[i]: (value, next index)."""
    if i >= len(buf):
        raise IndexError
    n = 1 << (buf[i] >> 6)
    if i + n > len(buf):
        raise IndexError
    v = buf[i] & 0x3F
    for b in buf[i + 1:i + n]:
        v = (v << 8) | b
    return v, i + n


def walk(p):
    """Walk the QUIC packets of one UDP payload (RFC 9000 §12.2).

    Yields (kind, start, pn_offset, end) per packet: kind is one of
    initial zrtt handshake retry short vn other-version malformed trailing;
    for initial/zrtt/handshake pn_offset is the offset of the protected
    packet number and end the end of the packet (from its Length field);
    otherwise pn_offset is None and end is len(p).  O(len(p)).
    """
    i = 0
    while i < len(p):
        first = p[i]
        if not first & 0x80:
            yield ("trailing" if i > 0 and not first & 0x40 else "short"), i, None, len(p)
            return
        try:
            if i + 6 > len(p):
                raise IndexError
            version = struct.unpack("!I", p[i + 1:i + 5])[0]
            if version == 0:
                yield "vn", i, None, len(p)
                return
            if version != 1:
                yield "other-version", i, None, len(p)
                return
            j = i + 6 + p[i + 5]
            if j >= len(p):
                raise IndexError
            j += 1 + p[j]
            kind = (first >> 4) & 3
            if kind == 3:
                if j > len(p):
                    raise IndexError
                yield "retry", i, None, len(p)
                return
            if kind == 0:
                tlen, j = varint(p, j)
                j += tlen
            length, j = varint(p, j)
            if j + length > len(p):
                raise IndexError
        except IndexError:
            yield "malformed", i, None, len(p)
            return
        yield LONG_TYPES[kind], i, j, j + length
        i = j + length


class Observer:
    def __init__(self, guests, server_port, dcid_len):
        self.guests = {ipaddress.ip_address(g).packed for g in guests}
        self.port = server_port
        self.dcid_len = dcid_len
        self.counts = {f"{m}-{d}": 0 for m in PER_DIR if m != "dcids" for d in DIRS}
        self.counts["ip-fragments"] = 0
        self.dcids = {d: set() for d in DIRS}
        self.client_ports = set()
        self.seen_ports = set()

    def count(self, metric, direction):
        self.counts[f"{metric}-{direction}"] += 1

    def frame(self, f):
        p = pkt.Frame(f)
        if p.l3 is None:
            return
        if p.frag_offset:
            # IPv4 names the protocol in every fragment; an IPv6 fragment's
            # upper layer is only known after reassembly.
            if (p.v6 or p.proto == 17) and (p.src in self.guests or p.dst in self.guests):
                self.counts["ip-fragments"] += 1
            return
        if p.proto == 17:
            self.udp(bytes(p.src), bytes(p.dst), p.ecn, p.frame[p.l4:p.end])

    def udp(self, src, dst, ecn, u):
        if len(u) < 8:
            return
        sport, dport, ulen = struct.unpack("!HHH", u[0:6])
        if self.port not in (sport, dport):
            return
        if src in self.guests:
            d = "from-guest"
            if dport == self.port:
                self.client_ports.add(sport)
        elif dst in self.guests:
            d = "to-guest"
            if dport == self.port:
                self.seen_ports.add(sport)
        else:
            return
        self.count("datagrams", d)
        self.count(ECN_NAMES[ecn], d)
        self.quic(u[8:ulen] if 8 <= ulen <= len(u) else u[8:], d)

    def quic(self, p, d):
        for kind, start, _, _ in walk(p):
            self.count(kind, d)
            if kind == "short" and self.dcid_len and start + 1 + self.dcid_len <= len(p):
                self.dcids[d].add(bytes(p[start + 1:start + 1 + self.dcid_len]))

    def metrics(self):
        m = dict(self.counts)
        if self.dcid_len:
            for d in DIRS:
                m["dcids-" + d] = len(self.dcids[d])
        m["client-ports"] = len(self.client_ports)
        m["client-ports-seen"] = len(self.seen_ports)
        return m


def parse_check(text):
    m = CHECK_RE.match(text)
    if not m:
        raise ValueError(f"bad check {text!r} (want METRIC OP N, OP one of >= <= == != > <)")
    return m.group(1), m.group(2), int(m.group(3))


def analyse(data, guests, server_port, dcid_len):
    obs = Observer(guests, server_port, dcid_len)
    for f in pcap_frames(data):
        obs.frame(f)
    return obs


def evaluate(metrics, checks):
    """Return (ok, text): every check with the observed value."""
    parts, failed = [], []
    for name, op, want in checks:
        got = metrics[name]
        good = OPS[op](got, want)
        parts.append("%s%s%d(%d)" % (name, op, want, got))
        if not good:
            failed.append("%s%s%d but observed %d" % (name, op, want, got))
    return not failed, "; ".join(failed) if failed else " ".join(parts) or "no checks"


def run(argv):
    ap = argparse.ArgumentParser(prog="pcap_quic.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap", nargs="?")
    ap.add_argument("checks", nargs="*")
    ap.add_argument("--expect", action="append", default=[])
    ap.add_argument("--guest", action="append")
    ap.add_argument("--server-port", type=int, default=443)
    ap.add_argument("--dcid-len", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.pcap:
        ap.error("PCAP is required")
    if not 0 <= a.dcid_len <= 20:
        ap.error("--dcid-len must be 0-20 (RFC 9000 §17.2)")
    guests = a.guest or ["10.0.2.15"]
    try:
        checks = [parse_check(c) for c in a.checks + a.expect]
        for g in guests:
            ipaddress.ip_address(g)
    except ValueError as e:
        ap.error(str(e))
    known = set(Observer(guests, a.server_port, a.dcid_len).metrics())
    for name, _, _ in checks:
        if name not in known:
            hint = " (needs --dcid-len)" if name.startswith("dcids-") else ""
            ap.error(f"unknown metric {name!r}{hint}")
    try:
        with open(a.pcap, "rb") as fh:
            obs = analyse(fh.read(), guests, a.server_port, a.dcid_len)
    except (OSError, PcapError) as e:
        print(f"pcap_quic: FAIL {a.pcap}: {e}", flush=True)
        return 1
    m = obs.metrics()
    print("pcap_quic: metrics " + " ".join("%s=%d" % kv for kv in sorted(m.items()) if kv[1]),
          flush=True)
    print(f"pcap_quic: client ports {sorted(obs.client_ports)}, seen by the guest server {sorted(obs.seen_ports)}", flush=True)
    if a.dcid_len:
        for d in DIRS:
            print("pcap_quic: short-header dcids {}: {}".format(d, " ".join(sorted(x.hex() for x in obs.dcids[d])) or "none"), flush=True)
    ok, text = evaluate(m, checks)
    print("pcap_quic: {} {}".format("ok" if ok else "FAIL", text), flush=True)
    return 0 if ok else 1


# -- self-test ---------------------------------------------------------------

def _enc_varint(v):
    if v < 0x40:
        return bytes([v])
    if v < 0x4000:
        return struct.pack("!H", 0x4000 | v)
    return struct.pack("!I", 0x80000000 | v)


def _long(kind, dcid, scid, body, token=b""):
    head = bytes([0xC0 | kind << 4 | 1]) + struct.pack("!I", 1)
    head += bytes([len(dcid)]) + dcid + bytes([len(scid)]) + scid
    if kind == 3:
        return head + body
    if kind == 0:
        head += _enc_varint(len(token)) + token
    return head + _enc_varint(len(body)) + body


def _short(dcid, body):
    return bytes([0x41]) + dcid + body


def _udp(sport, dport, data):
    return pkt.udp(b"", b"", sport, dport, data, csum=False)


def _ip4(src, dst, ecn, payload, frag=0):
    return pkt.ipv4(ipaddress.ip_address(src).packed, ipaddress.ip_address(dst).packed, 17, payload,
                    tos=ecn, frag=frag)


def _ip6(src, dst, ecn, payload, ext=b"", first_nh=17):
    return pkt.ipv6(ipaddress.ip_address(src).packed, ipaddress.ip_address(dst).packed, first_nh,
                    payload, tclass=ecn, ext=ext)


def _eth(payload, ethertype, vlan=False):
    mac = bytes.fromhex("525400123456")
    if vlan:
        return pkt.eth(bytes(6), mac, 0x8100, struct.pack("!HH", 5, ethertype) + payload, pad=False)
    return pkt.eth(bytes(6), mac, ethertype, payload, pad=False)


def _pcap(frames, endian="<", nanos=False):
    magic = 0xA1B23C4D if nanos else 0xA1B2C3D4
    out = struct.pack(endian + "IHHiIII", magic, 2, 4, 0, 0, 65535, 1)
    for n, f in enumerate(frames):
        out += struct.pack(endian + "IIII", n, 0, len(f), len(f)) + f
    return out


def selftest():
    g4, h4, g6, h6 = "10.0.2.15", "10.0.2.2", "fec0::5054:ff:fe12:3456", "fec0::2"
    d1, d2, d3 = b"\x11" * 8, b"\x22" * 8, b"\x33" * 8
    s1 = b"\x44" * 8
    frames = []

    def v4(src, dst, sport, dport, data, ecn=0, vlan=False, frag=0):
        frames.append(_eth(_ip4(src, dst, ecn, _udp(sport, dport, data), frag), 0x0800, vlan))

    # Host client 50000 -> guest :443: Initial with token, coalesced with
    # 0-RTT; ECT(0).
    v4(h4, g4, 50000, 443, _long(0, d1, s1, b"\x00" * 30, token=b"T" * 70)
       + _long(1, d1, s1, b"\x01" * 40), ecn=2)
    # Guest -> host: Retry, then Initial+Handshake+short coalesced, CE.
    v4(g4, h4, 443, 50000, _long(3, s1, d2, b"R" * 16 + b"\xaa" * 16), ecn=1)
    v4(g4, h4, 443, 50000, _long(0, s1, d2, b"\x00" * 10) + _long(2, s1, d2, b"\x02" * 300)
       + _short(s1, b"\x03" * 20), ecn=3)
    # Guest-bound short headers with two DCIDs (one tagged), a 0x00 tail
    # after a Handshake packet, a second client port.
    v4(h4, g4, 50000, 443, _short(d2, b"x" * 30), ecn=2, vlan=True)
    v4(h4, g4, 50001, 443, _short(d3, b"y" * 30), ecn=2)
    v4(h4, g4, 50001, 443, _long(2, d3, s1, b"z" * 20) + b"\x00" * 7)
    # Version negotiation and an unknown version.
    v4(g4, h4, 443, 50001, bytes([0x80]) + bytes(4) + b"\x08" + d3 + b"\x08" + s1 + struct.pack("!I", 1))
    v4(h4, g4, 50001, 443, bytes([0xC0]) + struct.pack("!I", 0x6B3343CF) + b"\x00\x00" + b"w" * 20)
    # A truncated Initial (Length past the end).
    v4(h4, g4, 50001, 443, _long(0, d1, s1, b"\x00" * 30)[:-5])
    # Non-QUIC UDP, foreign traffic, and a non-first fragment.
    v4(g4, h4, 53000, 53, b"dns")
    v4("10.0.2.9", h4, 443, 50000, _short(d1, b"q"))
    v4(h4, g4, 50000, 443, b"frag", frag=10)
    # The guest acting as client toward a reflector on its server port.
    v4(g4, "10.0.3.2", 49152, 443, _short(d1, b"c" * 8), ecn=2)
    v4(g4, "10.0.3.2", 49153, 443, _short(d1, b"c" * 8), ecn=2)
    # IPv6 with a hop-by-hop extension header, ECT(1); ARP noise.
    hbh = bytes([17, 0]) + bytes(6)
    frames.append(_eth(_ip6(h6, g6, 1, _udp(50002, 443, _short(d1, b"6" * 20)), ext=hbh, first_nh=0),
                       0x86DD))
    frames.append(_eth(_ip6(g6, h6, 2, _udp(443, 50002, _long(2, s1, d1, b"h" * 5))), 0x86DD))
    frames.append(_eth(bytes(28), 0x0806))

    want = {
        "datagrams-to-guest": 7, "datagrams-from-guest": 6,
        "initial-to-guest": 1, "zrtt-to-guest": 1, "handshake-to-guest": 1, "short-to-guest": 3,
        "other-version-to-guest": 1, "malformed-to-guest": 1, "trailing-to-guest": 1,
        "retry-from-guest": 1, "initial-from-guest": 1, "handshake-from-guest": 2,
        "short-from-guest": 3, "vn-from-guest": 1,
        "ect0-to-guest": 3, "ect1-to-guest": 1, "notect-to-guest": 3,
        "ect1-from-guest": 1, "ce-from-guest": 1, "ect0-from-guest": 3, "notect-from-guest": 1,
        "dcids-to-guest": 3, "dcids-from-guest": 2,
        "client-ports": 2, "client-ports-seen": 3, "ip-fragments": 1,
    }
    failures = []
    for endian, nanos in (("<", False), (">", True)):
        obs = analyse(_pcap(frames, endian, nanos), [g4, g6], 443, 8)
        got = obs.metrics()
        for k, v in got.items():
            if want.get(k, 0) != v:
                failures.append("%s%s %s: got %d want %d" % (endian, "ns" if nanos else "us", k, v,
                                                            want.get(k, 0)))
        if obs.client_ports != {49152, 49153} or obs.seen_ports != {50000, 50001, 50002}:
            failures.append(f"port sets {obs.client_ports!r} {obs.seen_ports!r}")
        if obs.dcids["to-guest"] != {d1, d2, d3} or obs.dcids["from-guest"] != {s1, d1}:
            failures.append(f"dcid sets {obs.dcids!r}")
    ok, _ = evaluate(got, [parse_check("retry-from-guest>=1"), parse_check("ce-from-guest == 1")])
    bad, text = evaluate(got, [parse_check("zrtt-from-guest>=1")])
    if not ok or bad or "observed 0" not in text:
        failures.append("check evaluation")
    for broken in (b"\x00" * 10, _pcap(frames)[:-3], _pcap([])[:20] + struct.pack("<I", 101)):
        try:
            analyse(broken, [g4], 443, 0)
            failures.append(f"accepted a broken pcap {broken[:24].hex()!r}")
        except PcapError:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.pcap")
        with open(path, "wb") as fh:
            fh.write(_pcap(frames))
        if run([path, "--guest", g4, "--guest", g6, "--dcid-len", "8", "retry-from-guest>=1",
                "--expect", "client-ports>=2", "--expect", "dcids-to-guest>=2"]) != 0:
            failures.append("command line with passing checks")
        if run([path, "--expect", "zrtt-from-guest>=1"]) != 1:
            failures.append("command line with a failing check")
    if failures:
        print("pcap_quic: selftest FAIL " + "; ".join(failures), flush=True)
        return 1
    print("pcap_quic: selftest ok", flush=True)
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(run(sys.argv[1:]))
