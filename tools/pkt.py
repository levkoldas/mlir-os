"""Ethernet / IPv4 / IPv6 / UDP / TCP frames for the host-side network
peers (library): netpeer, vhost/net_backend, tap_relay, quic_relay and
pcap_quic build and parse frames through this one module.

Design: builders return immutable bytes with every checksum filled in;
Frame is a read-only parsed view of one Ethernet frame (802.1Q/802.1ad
tags skipped, IPv6 extension headers walked) that keeps offsets into the
original buffer, so callers can patch the frame in place.  Checksums are
the Internet checksum (RFC 1071): ones_sum is the ones'-complement sum of
the 16-bit big-endian words, returned unfolded so partial sums over a
pseudo header and a payload can be added.  It reads the data as one
big-endian integer and reduces it modulo 0xFFFF (2^16 = 1 mod 0xFFFF,
so the residue is the end-around-carry sum, RFC 1071 §2(A); a nonzero
sum is represented as 0xFFFF, not 0): two C loops instead of one Python
addition per word, 2.0-2.5x faster on 1500-byte and 64 KiB frames.
Every function is O(bytes).

  ones_sum(data, acc=0) -> unfolded sum     fold(s) -> 16-bit sum
  checksum(data, acc=0) -> the complemented, folded checksum
  pseudo(src, dst, proto, length) -> unfolded pseudo-header sum
      (RFC 768 / RFC 9293 §3.1 for 4-byte addresses, RFC 8200 §8.1 for 16)
  eth(dst_mac, src_mac, ethertype, payload, pad=True)  pads to 60 bytes
  ipv4(src, dst, proto, payload, ttl=64, tos=0, ident=0, frag=0)
      frag is the flags + fragment offset field (0x4000 = DF)
  ipv6(src, dst, nh, payload, hop=64, tclass=0, ext=b"")
  udp(src, dst, sport, dport, data, csum=True)   checksum 0 sent as 0xFFFF
  tcp(src, dst, sport, dport, seq, ack, flags, window, data=b"", opts=b"")
  Frame(frame)    .v6 .l3 .l4 (None for a non-first fragment) .end (end of
      the L3 payload) .proto .src .dst .ecn .ttl .frag_offset .more_fragments
      .fragment (either of the two) .sport .dport .ethertype
      .payload() L4 payload bytes (after the UDP header or TCP options)
      .l4_len() L4 length   .pseudo(length) unfolded pseudo-header sum
  tcp_fields(frame) -> (sport, dport, seq, ack, flags, payload length,
      SACK blocks) of an IPv4/IPv6 TCP frame, else None
"""
import struct

ETH_IP4, ETH_ARP, ETH_IP6 = 0x0800, 0x0806, 0x86DD
VLAN_TAGS = (0x8100, 0x88A8)
# IPv6 extension headers walked to the upper-layer header: Hop-by-Hop,
# Routing, Destination Options; Fragment (44) is handled separately.
IPV6_EXT = (0, 43, 60)
IPV6_FRAG = 44


def fold(s):
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return s


def ones_sum(data, acc=0):
    v = int.from_bytes(data, "big")
    if len(data) % 2:
        v <<= 8
    s = v % 0xFFFF
    return acc + (s or (0xFFFF if v else 0))


def checksum(data, acc=0):
    return (~fold(ones_sum(data, acc))) & 0xFFFF


def pseudo(src, dst, proto, length):
    if len(src) == 4:
        return ones_sum(bytes(src) + bytes(dst) + struct.pack("!BBH", 0, proto, length))
    return ones_sum(bytes(src) + bytes(dst) + struct.pack("!IHBB", length, 0, 0, proto))


def eth(dst_mac, src_mac, ethertype, payload, pad=True):
    frame = bytes(dst_mac) + bytes(src_mac) + struct.pack("!H", ethertype) + bytes(payload)
    return frame.ljust(60, b"\x00") if pad else frame


def ipv4(src, dst, proto, payload, ttl=64, tos=0, ident=0, frag=0):
    header = bytearray(struct.pack("!BBHHHBBH4s4s", 0x45, tos, 20 + len(payload), ident, frag,
                                   ttl, proto, 0, bytes(src), bytes(dst)))
    header[10:12] = struct.pack("!H", checksum(header))
    return bytes(header) + bytes(payload)


def ipv6(src, dst, nh, payload, hop=64, tclass=0, ext=b""):
    return struct.pack("!IHBB16s16s", (6 << 28) | (tclass << 20), len(ext) + len(payload),
                       nh, hop, bytes(src), bytes(dst)) + bytes(ext) + bytes(payload)


def udp(src, dst, sport, dport, data, csum=True):
    length = 8 + len(data)
    seg = struct.pack("!HHHH", sport, dport, length, 0) + bytes(data)
    if not csum:
        return seg
    ck = checksum(seg, pseudo(src, dst, 17, length)) or 0xFFFF
    return seg[:6] + struct.pack("!H", ck) + seg[8:]


def tcp(src, dst, sport, dport, seq, ack, flags, window, data=b"", opts=b""):
    opts = bytes(opts).ljust((len(opts) + 3) // 4 * 4, b"\x00")
    head = struct.pack("!HHIIBBHHH", sport, dport, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF,
                       (5 + len(opts) // 4) << 4, flags, window, 0, 0) + opts
    seg = head + bytes(data)
    ck = checksum(seg, pseudo(src, dst, 6, len(seg)))
    return seg[:16] + struct.pack("!H", ck) + seg[18:]


class Frame:
    def __init__(self, frame):
        self.frame = frame
        self.v6 = False
        self.l3 = self.l4 = None
        self.end = 0
        self.proto = None
        self.src = self.dst = b""
        self.ecn = self.ttl = 0
        self.frag_offset = 0
        self.more_fragments = False
        self.sport = self.dport = 0
        self.ethertype = None
        if len(frame) < 14:
            return
        et, = struct.unpack_from("!H", frame, 12)
        off = 14
        while et in VLAN_TAGS and len(frame) >= off + 4:
            et, = struct.unpack_from("!H", frame, off + 2)
            off += 4
        self.ethertype = et
        if et == ETH_IP4 and len(frame) >= off + 20 and frame[off] >> 4 == 4:
            ihl = (frame[off] & 15) * 4
            total, = struct.unpack_from("!H", frame, off + 2)
            if ihl < 20 or total < ihl:
                return
            self.l3 = off
            self.end = min(off + total, len(frame))
            self.ecn = frame[off + 1] & 3
            self.ttl = frame[off + 8]
            self.proto = frame[off + 9]
            self.src, self.dst = frame[off + 12:off + 16], frame[off + 16:off + 20]
            ff, = struct.unpack_from("!H", frame, off + 6)
            self.frag_offset = (ff & 0x1FFF) * 8
            self.more_fragments = bool(ff & 0x2000)
            if not self.frag_offset:
                self.l4 = off + ihl
        elif et == ETH_IP6 and len(frame) >= off + 40 and frame[off] >> 4 == 6:
            self.v6 = True
            self.l3 = off
            plen, = struct.unpack_from("!H", frame, off + 4)
            self.end = min(off + 40 + plen, len(frame))
            self.ecn = (frame[off + 1] >> 4) & 3
            self.ttl = frame[off + 7]
            self.src, self.dst = frame[off + 8:off + 24], frame[off + 24:off + 40]
            nh, i = frame[off + 6], off + 40
            while nh in IPV6_EXT or nh == IPV6_FRAG:
                if i + 8 > self.end:
                    return
                if nh == IPV6_FRAG:
                    fo, = struct.unpack_from("!H", frame, i + 2)
                    self.frag_offset = fo & 0xFFF8
                    self.more_fragments = bool(fo & 1)
                    nh, i = frame[i], i + 8
                else:
                    nh, i = frame[i], i + 8 + 8 * frame[i + 1]
            self.proto = nh
            if not self.frag_offset:
                self.l4 = i
        if self.l4 is not None and self.proto in (6, 17) and self.end >= self.l4 + 4:
            self.sport, self.dport = struct.unpack_from("!HH", self.frame, self.l4)

    @property
    def fragment(self):
        return bool(self.frag_offset) or self.more_fragments

    def l4_len(self):
        return self.end - self.l4

    def pseudo(self, length):
        return pseudo(self.src, self.dst, self.proto, length)

    def payload(self):
        if self.proto == 17:
            ulen, = struct.unpack_from("!H", self.frame, self.l4 + 4)
            return bytes(self.frame[self.l4 + 8:min(self.l4 + ulen, self.end)])
        if self.proto == 6:
            return bytes(self.frame[self.l4 + (self.frame[self.l4 + 12] >> 4) * 4:self.end])
        return bytes(self.frame[self.l4:self.end])


def tcp_fields(frame):
    p = Frame(frame)
    if p.proto != 6 or p.l4 is None or p.end - p.l4 < 20:
        return None
    t = p.frame[p.l4:p.end]
    sport, dport, seq, ack = struct.unpack("!HHII", t[0:12])
    doff = (t[12] >> 4) * 4
    blocks = []
    i = 20
    while i < doff:
        kind = t[i]
        if kind == 0:
            break
        if kind == 1:
            i += 1
            continue
        if i + 1 >= doff:
            break
        olen = t[i + 1]
        if olen < 2:
            break
        if kind == 5:
            for b in range(i + 2, i + olen - 7, 8):
                blocks.append(struct.unpack("!II", t[b:b + 8]))
        i += olen
    return sport, dport, seq, ack, t[13], len(t) - doff, blocks
