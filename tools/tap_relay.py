#!/usr/bin/env python3
"""Packet relay between a QEMU socket netdev and a TAP device.

Runs inside the network namespace of tools/netns_tcp.sh: the guest's
virtio-net frames arrive as UDP datagrams (QEMU -netdev socket,udp=...) and
the Linux TCP stack of the namespace sits behind tap0 (10.0.2.2, MAC
52:55:0a:00:02:02).  Everything except TCP is answered by
tools/netpeer.py's Peer playing QEMU's user network (ARP
requests, DHCP, DNS, ICMP and UDP echo probes); TCP frames, IPv6 frames
and the guest's ARP replies cross to the TAP, every frame from the TAP
crosses to the guest.

Policy "reorder" disturbs the TCP data frames at packet level:
  guest -> Linux  every 7th data frame is held back until 3 more frames in
                  that direction have passed (or 3 ms elapsed): the guest's
                  RACK sees SACKs above the held segment, retransmits it
                  spuriously, and Linux answers the late duplicate with a
                  D-SACK (RFC 2883);
  Linux -> guest  every 11th data frame is sent twice in a row (the guest
                  must answer the copy with a D-SACK block equal to its
                  range) and every 13th is held back like above.
The relay checks the SACK options it carries: each duplicated frame
[seq, seq + len) must come back as the first SACK block of a guest ACK
(RFC 2883 §4 rules 1 and 3), and Linux's ACKs must carry D-SACKs (first
block below the cumulative ACK, or inside the second block, §5).
Policy "ce" marks Congestion Experienced (RFC 3168 §5) on every 16th
ECT TCP data frame in each direction and checks both ECN feedback loops:
the guest echoes the marks on Linux's data with ECE and Linux answers
with CWR; Linux echoes the marks on the guest's data with ECE and the
guest answers with CWR (IPv4 header checksum or IPv6 Traffic Class
patched in place).
Policy "ra" is "none" plus IPv6 router advertisements (RFC 4861 §6.2) on
behalf of tap0: every 3 s and in answer to a Router Solicitation, from
tap0's link-local address (/proc/net/if_inet6) and MAC, with router
lifetime 1800 s, MTU 1500 and the Prefix Information fd00:2::/64 (L, A
and R set, the prefix field carrying tap0's address fd00:2::2, RFC 6275
§7.2), so the guest autoconfigures and learns the host's global address;
the relay does not run the IPv4 echo probes then (tools/udp_echo_probe.py
probes over IPv6) and requires MLDv2 reports (RFC 3810) from the guest.
Policy "mcast" is "ra" plus a multicast querier and sender on tap0's
behalf (RFC 3376 / RFC 3810 host checks): it parses the guest's IGMPv3
Reports (each must go to 224.0.0.22 at its Ethernet multicast address
with TTL 1 and a Router Alert option) and MLDv2 Reports (hop limit 1, the
destination's 33:33 address), and once a CHANGE_TO_EXCLUDE record for
239.1.2.3 / ff15::1:2 arrived sends an IGMPv3 / MLDv2 General Query (Max
Resp 1 s, repeated every 2 s until a MODE_IS_EXCLUDE record for the group
answers it) and every 0.3 s a UDP datagram "mcast-v4 <n>" / "mcast-v6 <n>"
from 10.0.2.2 / fd00:2::2 to the group's MCAST_PORT (to the group's
Ethernet multicast MAC, so the guest's receive filter must admit it), plus
"mcast-other <n>" to 239.1.2.4, which the guest never joined; it requires
the join, query answer and leave (CHANGE_TO_INCLUDE) records of both
groups.  Guest UDP to 10.0.2.2:REFUSE_PORT crosses to the TAP, where
Linux answers ICMP Port Unreachable (nothing listens there).
Policy "none" forwards unchanged.

On SIGTERM it prints "tap_relay: <policy> ok ..." or "tap_relay: <policy>
FAILED ..." and exits 0 or 1.

usage: tap_relay.py none|reorder|ce|ra TAP LISTEN_PORT QEMU_PORT
       tap_relay.py mcast TAP LISTEN_PORT QEMU_PORT MCAST_PORT REFUSE_PORT
"""
import fcntl
import os
import select
import signal
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from netpeer import Peer
from pkt import Frame, checksum, eth, ipv4, ipv6, pseudo, tcp_fields, udp

TUNSETIFF = 0x400454CA
IFF_TAP = 0x0002
IFF_NO_PI = 0x1000
HOLD_FRAMES = 3
HOLD_SECONDS = 0.003
CE_EVERY = 16
TAP_MAC = bytes.fromhex("52550a000202")
HOST6 = bytes.fromhex("fd000002000000000000000000000002")
ALL_NODES = bytes.fromhex("ff020000000000000000000000000001")
RA_INTERVAL = 3.0
HOST4 = bytes([10, 0, 2, 2])
GROUP4 = bytes([239, 1, 2, 3])
OTHER4 = bytes([239, 1, 2, 4])
GROUP6 = bytes.fromhex("ff150000000000000000000000010002")
ALL_SYSTEMS = bytes([224, 0, 0, 1])
V3_REPORTS = bytes([224, 0, 0, 22])
ROUTER_ALERT4 = b"\x94\x04\x00\x00"
# Hop-by-Hop header: next header ICMPv6, Router Alert (MLD), PadN.
HBH_MLD = b"\x3a\x00\x05\x02\x00\x00\x01\x00"
MC_SEND_INTERVAL = 0.3
MC_QUERY_INTERVAL = 2.0


def log(msg):
    print("tap_relay: " + msg, flush=True)


def open_tap(name):
    fd = os.open("/dev/net/tun", os.O_RDWR)
    fcntl.ioctl(fd, TUNSETIFF, struct.pack("16sH", name.encode(), IFF_TAP | IFF_NO_PI))
    return fd


def seq_lt(a, b):
    return ((a - b) & 0xFFFFFFFF) >= 0x80000000


def seq_le(a, b):
    return a == b or seq_lt(a, b)


def is_dsack(ack, blocks):
    """RFC 2883 §5: the first block lies below the segment's cumulative
    ACK or within the second block."""
    if not blocks:
        return False
    s, e = blocks[0]
    if seq_lt(s, ack):
        return True
    if len(blocks) > 1:
        s2, e2 = blocks[1]
        return seq_le(s2, s) and seq_le(e, e2)
    return False


def mark_ce(frame):
    """Sets the ECN field of an IPv4/IPv6 frame to CE (3) in place."""
    p = Frame(frame)
    if p.v6:
        frame[p.l3 + 1] |= 0x30
    else:
        frame[p.l3 + 1] |= 3
        ihl = (frame[p.l3] & 15) * 4
        frame[p.l3 + 10:p.l3 + 12] = b"\x00\x00"
        frame[p.l3 + 10:p.l3 + 12] = struct.pack("!H", checksum(bytes(frame[p.l3:p.l3 + ihl])))


def tap_link_local(name):
    """tap0's IPv6 link-local address, None while it has none."""
    with open("/proc/net/if_inet6") as f:
        for line in f:
            addr, _, _, scope, _, ifname = line.split()
            if ifname == name and int(scope, 16) == 0x20:
                return bytes.fromhex(addr)
    return None


def router_advert(src):
    """RA from src (tap0's link-local address) to all nodes."""
    body = struct.pack("!BBHBBHII", 134, 0, 0, 64, 0, 1800, 0, 0)
    body += struct.pack("!BB", 1, 1) + TAP_MAC
    body += struct.pack("!BBHI", 5, 1, 0, 1500)
    body += struct.pack("!BBBBIII", 3, 4, 64, 0xE0, 86400, 14400, 0) + HOST6
    ck = checksum(body, pseudo(src, ALL_NODES, 58, len(body)))
    body = body[:2] + struct.pack("!H", ck) + body[4:]
    return eth(bytes.fromhex("333300000001"), TAP_MAC, 0x86DD, ipv6(src, ALL_NODES, 58, body, hop=255))


def mac4(group):
    """RFC 1112 §6.4 Ethernet address of an IPv4 group."""
    return bytes([1, 0, 0x5E, group[1] & 0x7F, group[2], group[3]])


def mac6(group):
    """RFC 2464 §7 Ethernet address of an IPv6 group."""
    return b"\x33\x33" + bytes(group[12:])


def ipv4_ra(src, dst, proto, payload):
    """IPv4 with the Router Alert option and TTL 1 (IGMP, RFC 3376 §4)."""
    header = bytearray(struct.pack("!BBHHHBBH4s4s", 0x46, 0xC0, 24 + len(payload), 0, 0, 1, proto,
                                   0, bytes(src), bytes(dst))) + ROUTER_ALERT4
    header[10:12] = struct.pack("!H", checksum(bytes(header)))
    return bytes(header) + bytes(payload)


class Mcast:
    """Querier and sender for the guest's multicast groups (policy mcast)."""

    def __init__(self, to_guest, port):
        self.to_guest = to_guest
        self.port = port
        self.seen = set()          # (family, record type, group) from the guest
        self.bad = []              # malformed reports
        self.query_at = {4: None, 6: None}
        self.sent = {4: 0, 6: 0}
        self.next_send = 0.0

    def report(self, p, frame):
        """Records the group records of a guest IGMPv3 / MLDv2 Report."""
        m = bytes(frame[p.l4:p.end])
        if not p.v6:
            ihl = (frame[p.l3] & 15) * 4
            if p.ttl != 1 or p.dst != V3_REPORTS or ihl != 24 or \
                    bytes(frame[p.l3 + 20:p.l3 + 24]) != ROUTER_ALERT4 or \
                    bytes(frame[:6]) != mac4(V3_REPORTS):
                self.bad.append("igmp header ttl=%d ihl=%d mac=%s" % (p.ttl, ihl, bytes(frame[:6]).hex()))
            if checksum(m):
                self.bad.append("igmp checksum")
            fam, alen, hlen = 4, 4, 8
        else:
            if p.ttl != 1 or bytes(frame[:6]) != mac6(p.dst):
                self.bad.append("mld hop limit %d mac %s" % (p.ttl, bytes(frame[:6]).hex()))
            fam, alen, hlen = 6, 16, 20
        n, = struct.unpack_from("!H", m, 6)
        off = 8
        for _ in range(n):
            rtype, aux, nsrc = struct.unpack_from("!BBH", m, off)
            group = m[off + 4:off + 4 + alen]
            self.seen.add((fam, rtype, group))
            off += hlen + nsrc * alen + aux * 4

    def has(self, fam, rtype):
        return (fam, rtype, GROUP4 if fam == 4 else GROUP6) in self.seen

    def from_guest(self, frame):
        """True when the frame was an IGMP message (not forwarded)."""
        p = Frame(frame)
        if p.l4 is None:
            return False
        if not p.v6 and p.proto == 2:
            if frame[p.l4] == 0x22:
                self.report(p, frame)
            return True
        if p.v6 and p.proto == 58 and frame[p.l4] == 143:
            self.report(p, frame)
        return False

    def query(self, fam, src6):
        if fam == 4:
            q = bytearray(struct.pack("!BBH4sBBH", 0x11, 10, 0, bytes(4), 2, 125, 0))
            q[2:4] = struct.pack("!H", checksum(bytes(q)))
            self.to_guest(eth(mac4(ALL_SYSTEMS), TAP_MAC, 0x0800, ipv4_ra(HOST4, ALL_SYSTEMS, 2, q)))
        else:
            q = bytearray(struct.pack("!BBHHH16sBBH", 130, 0, 0, 1000, 0, bytes(16), 2, 125, 0))
            q[2:4] = struct.pack("!H", checksum(bytes(q), pseudo(src6, ALL_NODES, 58, len(q))))
            self.to_guest(eth(mac6(ALL_NODES), TAP_MAC, 0x86DD,
                              ipv6(src6, ALL_NODES, 0, q, hop=1, ext=HBH_MLD)))

    def tick(self, now, src6):
        for fam in (4, 6):
            if not self.has(fam, 4) or self.has(fam, 2) or (fam == 6 and src6 is None):
                continue
            at = self.query_at[fam]
            if at is None or now - at >= MC_QUERY_INTERVAL:
                self.query(fam, src6)
                self.query_at[fam] = now
        if now < self.next_send:
            return
        self.next_send = now + MC_SEND_INTERVAL
        if self.has(4, 4) and not self.has(4, 3):
            self.sent[4] += 1
            for group, text in ((GROUP4, b"mcast-v4 "), (OTHER4, b"mcast-other ")):
                data = text + str(self.sent[4]).encode()
                self.to_guest(eth(mac4(group), TAP_MAC, 0x0800,
                                  ipv4(HOST4, group, 17, udp(HOST4, group, 5000, self.port, data), ttl=1)))
        if self.has(6, 4) and not self.has(6, 3):
            self.sent[6] += 1
            data = b"mcast-v6 " + str(self.sent[6]).encode()
            self.to_guest(eth(mac6(GROUP6), TAP_MAC, 0x86DD,
                              ipv6(HOST6, GROUP6, 17, udp(HOST6, GROUP6, 5000, self.port, data), hop=1)))

    def verdict(self):
        need = [(f, t) for f in (4, 6) for t in (4, 2, 3)]
        missing = ["%s/%d" % ("igmp" if f == 4 else "mld", t) for f, t in need if not self.has(f, t)]
        ok = not missing and not self.bad
        text = "multicast: records %s, missing %s, bad %s, sent v4 %d v6 %d" % (
            " ".join("%d:%d:%s" % (f, t, g.hex()) for f, t, g in sorted(self.seen)),
            missing or "none", self.bad or "none", self.sent[4], self.sent[6])
        return ok, text


class Direction:
    """Forwarding with the hold-back policy for one direction."""

    def __init__(self, send, every):
        self.send = send
        self.every = every
        self.count = 0
        self.held = []     # [frame, frames still to pass, deadline]
        self.holds = 0

    def forward(self, frame, data_frame, now):
        if data_frame and self.every:
            self.count += 1
            if self.count % self.every == 0:
                self.held.append([frame, HOLD_FRAMES, now + HOLD_SECONDS])
                self.holds += 1
                return
        self.send(frame)
        for h in self.held:
            h[1] -= 1
        self.release(now)

    def release(self, now):
        keep = []
        for h in self.held:
            if h[1] <= 0 or now >= h[2]:
                self.send(h[0])
            else:
                keep.append(h)
        self.held = keep


def main():
    mcast = len(sys.argv) == 7 and sys.argv[1] == "mcast"
    if not mcast and (len(sys.argv) != 5 or sys.argv[1] not in ("none", "reorder", "ce", "ra")):
        raise SystemExit(__doc__)
    policy, tap_name = sys.argv[1], sys.argv[2]
    listen_port, qemu_port = int(sys.argv[3]), int(sys.argv[4])
    reorder = policy == "reorder"
    ce = policy == "ce"
    ra = policy in ("ra", "mcast")
    tap = open_tap(tap_name)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", listen_port))
    ready(listen_port)
    guest = ("127.0.0.1", qemu_port)
    responder = Peer(lambda frame: sock.sendto(frame, guest), "tap_relay")

    def to_guest(frame):
        sock.sendto(frame, guest)

    def to_tap(frame):
        os.write(tap, frame)

    mc = Mcast(to_guest, int(sys.argv[5])) if mcast else None
    refuse_port = int(sys.argv[6]) if mcast else None

    g2h = Direction(to_tap, 7 if reorder else 0)
    h2g = Direction(to_guest, 13 if reorder else 0)
    dup_every = 11 if reorder else 0
    h2g_data = 0
    pending = {}          # (guest port, seq, end) -> duplicated, not yet reported
    reported = 0
    duplicated = 0
    linux_dsacks = 0
    frames = [0, 0]
    # CE marks, ECE echoes and CWR answers: guest -> Linux direction
    # (marked guest data, Linux ECE, guest CWR) and the reverse.
    ecn = {"g_marked": 0, "linux_ece": 0, "guest_cwr": 0,
           "l_marked": 0, "guest_ece": 0, "linux_cwr": 0}
    ect_count = [0, 0]
    ra_sent, ra_next, mld_reports = 0, 0.0, 0
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    while not stop:
        timeout = 0.001 if (g2h.held or h2g.held) else 0.1
        try:
            readable, _, _ = select.select([sock, tap], [], [], timeout)
        except InterruptedError:
            continue
        now = time.monotonic()
        if mc is not None:
            mc.tick(now, tap_link_local(tap_name))
        if ra and now >= ra_next:
            src = tap_link_local(tap_name)
            if src is not None:
                to_guest(router_advert(src))
                ra_sent += 1
                ra_next = now + RA_INTERVAL
        if sock in readable:
            frame, _ = sock.recvfrom(65536)
            frames[0] += 1
            ethertype = frame[12:14]
            view = tcp_fields(frame)
            if mc is not None and mc.from_guest(frame):
                pass
            elif mc is not None and ethertype == b"\x08\x00" and Frame(frame).proto == 17 and \
                    Frame(frame).dport == refuse_port:
                to_tap(frame)
            elif view is not None:
                sport, dport, seq, ack, flags, plen, blocks = view
                if blocks:
                    s, e = blocks[0]
                    key = (sport, s, e)
                    if key in pending:
                        del pending[key]
                        reported += 1
                data = plen > 0 and not flags & 0x07
                if ce:
                    ecn["guest_ece"] += bool(flags & 0x40) and not flags & 0x02
                    ecn["guest_cwr"] += bool(flags & 0x80) and not flags & 0x02
                    if data and Frame(frame).ecn in (1, 2):
                        ect_count[0] += 1
                        if ect_count[0] % CE_EVERY == 0:
                            frame = bytearray(frame)
                            mark_ce(frame)
                            frame = bytes(frame)
                            ecn["g_marked"] += 1
                g2h.forward(frame, data, now)
            elif ethertype == b"\x08\x06" and len(frame) >= 22 and frame[20:22] == b"\x00\x02":
                to_tap(frame)
            elif ethertype == b"\x86\xdd":
                p = Frame(frame)
                if ra and p.proto == 58 and p.l4 is not None and frame[p.l4] == 133:
                    ra_next = now
                if ra and p.proto == 58 and p.l4 is not None and frame[p.l4] == 143:
                    mld_reports += 1
                to_tap(frame)
            elif ethertype in (b"\x08\x06", b"\x08\x00"):
                responder.handle(frame)
        if tap in readable:
            frame = os.read(tap, 65536)
            frames[1] += 1
            view = tcp_fields(frame)
            if view is None:
                if frame[12:14] in (b"\x08\x06", b"\x08\x00", b"\x86\xdd"):
                    to_guest(frame)
            else:
                sport, dport, seq, ack, flags, plen, blocks = view
                if is_dsack(ack, blocks):
                    linux_dsacks += 1
                data = plen > 0 and not flags & 0x07
                if ce:
                    ecn["linux_ece"] += bool(flags & 0x40) and not flags & 0x02
                    ecn["linux_cwr"] += bool(flags & 0x80) and not flags & 0x02
                    if data and Frame(frame).ecn in (1, 2):
                        ect_count[1] += 1
                        if ect_count[1] % CE_EVERY == 0:
                            frame = bytearray(frame)
                            mark_ce(frame)
                            frame = bytes(frame)
                            ecn["l_marked"] += 1
                if data and dup_every:
                    h2g_data += 1
                    if h2g_data % dup_every == 0:
                        to_guest(frame)
                        to_guest(frame)
                        pending[(dport, seq, (seq + plen) & 0xFFFFFFFF)] = True
                        duplicated += 1
                        continue
                h2g.forward(frame, data, now)
        g2h.release(now)
        h2g.release(now)
        if not ra:
            responder.probe(now)

    for d in (g2h, h2g):
        d.release(float("inf"))
    summary = ("%d frames from the guest, %d from Linux; %d held guest->Linux, %d held "
               "Linux->guest; %d duplicated, %d reported by guest D-SACKs; %d Linux D-SACKs; "
               "responder: %d ICMP echo replies, %d UDP echoes"
               % (frames[0], frames[1], g2h.holds, h2g.holds, duplicated, reported, linux_dsacks,
                  responder.icmp_ok, responder.udp_next))
    ok = frames[0] > 0 and frames[1] > 0
    if reorder:
        ok = ok and duplicated >= 20 and reported == duplicated and linux_dsacks >= 1 \
            and g2h.holds >= 20
    if ce:
        summary += "; ECN: {}".format(" ".join("%s=%d" % kv for kv in ecn.items()))
        ok = ok and ecn["g_marked"] >= 1 and ecn["l_marked"] >= 1 and all(
            ecn[k] >= 1 for k in ("linux_ece", "guest_cwr", "guest_ece", "linux_cwr"))
    if ra:
        summary += "; %d router advertisements, %d MLDv2 reports" % (ra_sent, mld_reports)
        ok = ok and ra_sent >= 1 and mld_reports >= 1
    if mc is not None:
        mok, text = mc.verdict()
        summary += "; " + text
        ok = ok and mok
    log("{} {} {}".format(policy, "ok" if ok else "FAILED", summary))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    main()
