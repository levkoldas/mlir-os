#!/usr/bin/env python3
"""vhost-user virtio-net back-end with multiple queue pairs and offloads.

The device side of virtio 1.2 §5.1 for the guest driver
(guest/net/netdrv.mlir), on the vhost-user library in vhost_user.py.  Two
front-ends:

  --frontend netdev   QEMU's virtio-net-pci on `-netdev vhost-user,queues=P`:
      QEMU owns the configuration space and the control queue (it enables
      the rings of the active pairs on VQ_PAIRS_SET, so the back-end
      steers by flow automatically, §5.1.6.5.5) and the back-end serves
      the 2P data queues.  Offered: CSUM, GUEST_CSUM, GUEST_TSO4/6,
      HOST_TSO4/6, MRG_RXBUF, MQ (VHOST_USER_PROTOCOL_F_MQ, GET_QUEUE_NUM =
      P).  QEMU never offers RSS or HASH_REPORT over vhost-user (it would
      need its eBPF steering program attached to the back-end).
  --frontend device   QEMU's generic vhost-user-test-device-pci with
      virtio-id=1: the back-end is the whole device, including the
      configuration space (§5.1.4: mac, status, max_virtqueue_pairs, mtu,
      speed, duplex, rss_max_key_size, rss_max_indirection_table_length,
      supported_hash_types) and the control queue (§5.1.6.5:
      VIRTIO_NET_CTRL_MQ_VQ_PAIRS_SET, _RSS_CONFIG, _HASH_CONFIG and
      VIRTIO_NET_CTRL_NOTF_COAL).  Offers additionally MTU, MAC, STATUS,
      CTRL_VQ, MQ, RSS, HASH_REPORT, NOTF_COAL and VQ_NOTF_COAL;
      --no-mrg withholds MRG_RXBUF so a driver taking GUEST_TSO must post
      big receive buffers (§5.1.6.3.1).

Transmit (§5.1.6.2): each chain is the driver's header (12 bytes, 20 with
HASH_REPORT) and an Ethernet frame.  NEEDS_CSUM is completed (the field
holds the pseudo-header sum; the 16-bit ones' complement sum from
csum_start is added) and then the L4 checksum is verified from scratch
against an independently computed pseudo header, so a wrong seed from the
driver is counted as an error.  GSO frames (TCPV4/TCPV6, which require
NEEDS_CSUM and HOST_TSO4/6) are segmented at gso_size like a NIC: IPv4
total length, identification + i and header checksum, TCP sequence + the
segment's offset, FIN/PSH only on the last segment, CWR only on the first,
and a fresh checksum per segment; hdr_len must cover the headers.  The
resulting frames go to the link peer.  The transmit queue a flow last used
is remembered for automatic receive steering.

Receive (§5.1.6.3-4): frames for the guest are steered (RSS: Toeplitz hash
of the configured key over the configured hash types, the indirection
table entry hash & mask or the unclassified queue; otherwise the receive
queue of the pair on which the flow last transmitted, else pair 0) and
written with num_buffers (MRG_RXBUF: as many buffers as the frame needs,
one used-index update) and, with HASH_REPORT, hash_value / hash_report.
TCP payload from the link peer is coalesced into GSO frames (gso_type
TCPV4/6, gso_size = the guest's MSS, hdr_len) with NEEDS_CSUM when
GUEST_TSO4/6 were negotiated; other TCP frames carry a full checksum and
DATA_VALID with GUEST_CSUM; the link peer's own services (DHCP, DNS, ICMP,
UDP echo probes) send fully checksummed frames without flags so the
driver's software verification runs too.  Frames wait in a per-queue
backlog (a deque, at most 4096 frames: O(1) at both ends) while the queue
has no buffers.

Notification coalescing (virtio 1.3 §5.1.6.5.6, NOTF_COAL / VQ_NOTF_COAL,
device mode): TX_SET / RX_SET {le32 max_packets, le32 max_usecs} set every
transmit / receive queue, VQ_SET {le16 vq_index, le16 reserved, coal} one
queue, VQ_GET {le16 vq_index, le16 reserved} returns the queue's coal after
the ack.  Each setting is logged ("net_backend: notf_coal ...").  A data
queue with max_usecs > 0 and max_packets != 1 really coalesces: the used
buffer notification (call eventfd, still subject to the driver's
suppression) is held from the first unsignalled completion until
max_packets completions accumulated or max_usecs elapsed (the select loop
wakes at the earliest deadline); O(1) per completion.  The summary prints
the signals sent and completions per receive queue.

Link peer: tools/netpeer.py (ARP, DHCP 10.0.2.15/24, DNS, SNTP, ICMP and
UDP echo probes) plus
  * IP protocol 253 (RFC 3692 experimentation) reflector for the guest's
    steering test (guest/test/net/netdrv_mq_test.mlir): payload "R0MQ",
    u32 task, u32 seq, u16 sending pair, u16 transmit queue (filled in
    here), u32 reflection source address (0 = the original destination);
    the reflection swaps the addresses (or uses the given source);
  * IP protocol 254 (RFC 3692) burst source for the coalescing test
    (guest/test/net/netcoal_test.mlir): payload "R0CB", be32 count (at
    most 128) asks for count copies of the payload (be32 sequence at
    offset 8) delivered back to back to the guest;
  * a TCP endpoint at 10.0.2.2:20300 (RFC 9293 subset: MSS and window
    scale options, cumulative ACKs, go-back-N retransmission after 1 s
    without progress (the RFC 6298 minimum RTO), FIN both ways): it
    receives BULK bytes of
    (i * 7 + (i >> 11)) & 255 and verifies every byte, and after the
    guest's FIN sends BULK bytes of (i * 13 + (i >> 11)) & 255 and its FIN.

When QEMU disconnects the back-end prints its counters and "net_backend:
ok" when every expectation held (each transmit queue carried reflector
traffic, checksum offload frames without errors, no TSO errors (and TSO
frames with --expect-tso), the TCP exchange completed, GSO frames
delivered when GUEST_TSO was negotiated, an accepted RSS configuration in
device mode).

Threads (vhost_user.py): every ring has its worker, so the pairs'
transmit rings copy, complete and verify checksums and segment TSO frames
in parallel, and the receive rings drain their backlogs in parallel.  The
link behind the device (link peer, TCP endpoint, flow table, steering
configuration) is one machine under the `link` lock; a receive ring's
backlog and a ring's coalescing state are under that ring's lock (lock
order: link, then ring locks).  Per-pair counters are written by one
ring each and summed in the summary.

Costs: O(bytes) per frame for checksums and copies, O(input bits) per
Toeplitz hash, O(1) flow-table lookups.

usage: net_backend.py SOCKET [--frontend netdev|device] [--pairs P]
                             [--no-mrg] [--expect-tso]
"""
import argparse
import collections
import os
import random
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import vhost_user as vu  # noqa: E402
from netpeer import GW_IP, GW_MAC, Peer  # noqa: E402
from pkt import ETH_IP4, Frame, eth, fold, ipv4, ones_sum, pseudo  # noqa: E402

F_CSUM, F_GUEST_CSUM, F_MTU, F_MAC = 0, 1, 3, 5
F_GUEST_TSO4, F_GUEST_TSO6, F_HOST_TSO4, F_HOST_TSO6 = 7, 8, 11, 12
F_MRG_RXBUF, F_STATUS, F_CTRL_VQ, F_MQ = 15, 16, 17, 22
F_HASH_REPORT, F_RSS = 57, 60
F_VQ_NOTF_COAL, F_NOTF_COAL = 52, 53

HDR_F_NEEDS_CSUM, HDR_F_DATA_VALID = 1, 2
GSO_NONE, GSO_TCPV4, GSO_TCPV6 = 0, 1, 4

HASH_IPV4, HASH_TCPV4, HASH_UDPV4 = 1, 2, 4
HASH_IPV6, HASH_TCPV6, HASH_UDPV6 = 8, 16, 32
SUPPORTED_HASH = 0x3F
REPORT_IPV4, REPORT_TCPV4, REPORT_UDPV4 = 1, 2, 3
REPORT_IPV6, REPORT_TCPV6, REPORT_UDPV6 = 4, 5, 6

CTRL_MQ = 4
CTRL_NOTF_COAL = 6
COAL_TX_SET, COAL_RX_SET, COAL_VQ_SET, COAL_VQ_GET = 0, 1, 2, 3
MQ_VQ_PAIRS_SET, MQ_RSS_CONFIG, MQ_HASH_CONFIG = 0, 1, 2
NET_OK, NET_ERR = 0, 1

RSS_MAX_KEY = 40
RSS_MAX_TABLE = 128
MTU = 1500
BACKLOG = 4096
TCP_PORT = 20300
BULK = 8 << 20
MQ_PROTO = 253
BURST_PROTO = 254


def toeplitz(key, data):
    k = int.from_bytes(key, "big")
    kbits = len(key) * 8
    v = int.from_bytes(data, "big")
    n = len(data) * 8
    h = 0
    for i in range(n):
        if v >> (n - 1 - i) & 1:
            h ^= (k >> (kbits - 32 - i)) & 0xFFFFFFFF
    return h


# Microsoft RSS verification suite (IPv4): (src, sport, dst, dport, ip hash,
# tcp hash) with the specification's default key.
MS_KEY = bytes.fromhex("6d5a56da255b0ec24167253d43a38fb0d0ca2bcbae7b30b477cb2da38030f20c6a42b73bbeac01fa")
MS_VECTORS = [
    ("66.9.149.187", 2794, "161.142.100.80", 1766, 0x323E8FC2, 0x51CCC178),
    ("199.92.111.2", 14230, "65.69.140.83", 4739, 0xD718262A, 0xC626B0EA),
    ("24.19.198.95", 12898, "12.22.207.184", 38024, 0xD2D0A5DE, 0x5C2B394A),
    ("38.27.205.30", 48228, "209.142.163.6", 2217, 0x82989176, 0xAFC7327F),
    ("153.39.163.191", 44251, "202.188.127.2", 1303, 0x5D1809C5, 0x10E828A2),
]


def self_test():
    for s, sp, d, dp, hip, htcp in MS_VECTORS:
        a = bytes(int(x) for x in s.split(".")) + bytes(int(x) for x in d.split("."))
        if toeplitz(MS_KEY, a) != hip or toeplitz(MS_KEY, a + struct.pack("!HH", sp, dp)) != htcp:
            raise SystemExit("net_backend: Toeplitz self-test failed")


_BLOCKS = {}
_SHIFT = [bytes((x + k) & 255 for x in range(256)) for k in range(256)]


def pattern(mul, offset, n):
    """Bytes (i * mul + (i >> 11)) & 255 for i in [offset, offset + n):
    within a 2048-byte block i >> 11 is constant (and 2048 * mul = 0 mod
    256), so each block is the block-0 bytes shifted by the block number."""
    base = _BLOCKS.get(mul)
    if base is None:
        base = _BLOCKS[mul] = bytes((j * mul) & 255 for j in range(2048))
    out = bytearray()
    i, end = offset, offset + n
    while i < end:
        lo = i & 2047
        take = min(2048 - lo, end - i)
        out += base[lo:lo + take].translate(_SHIFT[(i >> 11) & 255])
        i += take
    return bytes(out)


class Stats:
    def __init__(self, pairs):
        # Per pair: a transmit counter is written by its ring's worker only,
        # a receive counter under its receive ring's lock; the scalars under
        # the link lock.  The summary adds the pairs up.
        self.tx = [0] * pairs
        self.rx = [0] * pairs
        self.csum = [0] * pairs
        self.csum_err = [0] * pairs
        self.tso = [0] * pairs
        self.tso_segments = [0] * pairs
        self.tso_err = [0] * pairs
        self.rx_gso = 0
        self.rx_merged = [0] * pairs
        self.rx_drop = [0] * pairs
        self.reflect = [0] * pairs
        self.rss_ok = False
        self.hash_reports = 0
        self.errors = []
        self.signals = [0] * pairs      # receive queue notifications sent
        self.completions = [0] * pairs  # receive queue completions
        self.bursts = 0


class Coal:
    """Notification coalescing state of one data queue."""

    def __init__(self):
        self.packets = 0
        self.usecs = 0
        self.old = None         # used index at the first held completion
        self.held = 0
        self.deadline = 0.0

    def coalesces(self):
        return self.usecs > 0 and self.packets != 1


class TcpEndpoint:
    """One connection at 10.0.2.2:20300 (see the module docstring)."""

    def __init__(self, net, guest_mac, guest_ip, guest_port, syn):
        self.net = net
        self.mac = guest_mac
        self.gip = guest_ip
        self.gport = guest_port
        self.iss = random.getrandbits(32)
        self.irs = syn["seq"]
        self.rcv = 0               # guest bytes received in order
        self.fin_rcvd = False
        self.una = 0               # our bytes acknowledged
        self.nxt = 0               # our bytes sent
        self.fin_sent = False
        self.fin_acked = False
        self.mss = syn["mss"] or 536
        self.wscale = syn["wscale"]
        self.our_ws = 7 if self.wscale is not None else 0
        self.win = syn["win"]
        self.last_progress = self.t0 = time.monotonic()
        self.retransmits = 0
        self.need_ack = False
        self.rx_bad = 0
        self.send_segment(0x12, self.iss, b"", syn_ack=True)

    # sequence numbers
    def seq(self, off):
        return (self.iss + 1 + off) & 0xFFFFFFFF

    def ack_no(self):
        return (self.irs + 1 + self.rcv + (1 if self.fin_rcvd else 0)) & 0xFFFFFFFF

    def adv_window(self):
        return min(0xFFFF, (4 << 20) >> self.our_ws)

    def tcp_header(self, flags, seq, opts=b""):
        hl = 20 + len(opts)
        return struct.pack("!HHIIBBHHH", TCP_PORT, self.gport, seq, self.ack_no(),
                           (hl // 4) << 4, flags, self.adv_window(), 0, 0) + opts

    def send_segment(self, flags, seq, data, syn_ack=False):
        opts = b""
        if syn_ack:
            opts = struct.pack("!BBH", 2, 4, 1460)
            if self.wscale is not None:
                opts += struct.pack("!BBBB", 1, 3, 3, self.our_ws)
        th = bytearray(self.tcp_header(flags, seq, opts))
        if syn_ack:
            # The window of a SYN segment is never scaled (RFC 7323 §2.2).
            struct.pack_into("!H", th, 14, 0xFFFF)
        self.net.send_tcp(self.mac, self.gip, bytes(th), data, self.mss)

    def input(self, seg):
        flags = seg["flags"]
        if flags & 0x04:
            self.net.tcp_closed(self, "reset by guest")
            return
        if flags & 0x10:
            acked = (seg["ack"] - self.seq(0)) & 0xFFFFFFFF
            if self.fin_sent and acked == self.nxt + 1:
                self.fin_acked = True
                acked = self.nxt
            if self.una < acked <= self.nxt:
                self.una = acked
                self.last_progress = time.monotonic()
            self.win = seg["win"] << (self.wscale or 0)
        data = seg["data"]
        if data or flags & 0x01:
            off = (seg["seq"] - self.irs - 1) & 0xFFFFFFFF
            if off <= self.rcv < off + len(data):
                fresh = data[self.rcv - off:]
                want = pattern(7, self.rcv, len(fresh))
                if fresh != want:
                    self.rx_bad += 1
                    self.net.stats.errors.append(f"tcp: payload mismatch at {self.rcv}")
                self.rcv += len(fresh)
            if flags & 0x01 and off + len(data) == self.rcv and not self.fin_rcvd:
                self.fin_rcvd = True
            self.need_ack = True
        self.pump()
        if self.fin_acked and self.fin_rcvd:
            self.net.tcp_closed(self, None)

    def pump(self):
        if not self.fin_rcvd:
            return
        limit = self.una + max(self.win, self.mss)
        while self.nxt < BULK and self.nxt < limit:
            room = min(BULK - self.nxt, limit - self.nxt, self.net.max_tcp_payload(self.mss))
            data = pattern(13, self.nxt, room)
            flags = 0x18 if self.nxt + room == BULK else 0x10
            self.send_segment(flags, self.seq(self.nxt), data)
            self.nxt += room
            self.need_ack = False
        if self.nxt == BULK and not self.fin_sent:
            self.send_segment(0x11, self.seq(BULK), b"")
            self.fin_sent = True
            self.need_ack = False

    def flush_ack(self):
        if self.need_ack:
            self.send_segment(0x10, self.seq(self.nxt) if not self.fin_sent else self.seq(BULK + 1), b"")
            self.need_ack = False

    def tick(self, now):
        if (self.una < self.nxt or (self.fin_sent and not self.fin_acked)) and now - self.last_progress > 1.0:
            self.nxt = self.una
            self.fin_sent = False
            self.retransmits += 1
            self.last_progress = now
            self.pump()


class LinkPeer(Peer):
    def __init__(self, net):
        super().__init__(net.deliver_plain, "net_backend")
        self.net = net

    def ip_other(self, src_mac, header, proto, payload):
        if proto == MQ_PROTO:
            self.net.reflect(src_mac, header, payload)
        elif proto == BURST_PROTO and len(payload) >= 12 and payload[:4] == b"R0CB":
            self.net.burst(src_mac, header, payload)
        elif proto == 6:
            self.net.tcp_input(src_mac, header, payload)


class NetDevice(vu.Device):
    def __init__(self, args):
        self.args = args
        self.pairs = args.pairs
        self.device_mode = args.frontend == "device"
        feats = [F_CSUM, F_GUEST_CSUM, F_GUEST_TSO4, F_GUEST_TSO6, F_HOST_TSO4, F_HOST_TSO6, F_MQ]
        if not args.no_mrg:
            feats.append(F_MRG_RXBUF)
        if self.device_mode:
            feats += [F_MTU, F_MAC, F_STATUS, F_CTRL_VQ, F_RSS, F_HASH_REPORT,
                      F_NOTF_COAL, F_VQ_NOTF_COAL]
            self.protocol_features = 1 << vu.PROTO_CONFIG
            self.num_queues = 2 * self.pairs + 1
        else:
            self.protocol_features = 1 << vu.PROTO_MQ
            self.num_queues = 2 * self.pairs
        self.features = sum(1 << b for b in feats)
        self.queue_num = self.pairs
        self.mac = bytes.fromhex("525400a10001")
        self.stats = Stats(self.pairs)
        self.backlog = [collections.deque() for _ in range(self.pairs)]
        self.flows = {}
        self.cur_txq = 0
        self.active_pairs = 1 if self.device_mode else self.pairs
        self.rss = None             # (types, table, unclassified, key)
        self.hash_cfg = None        # (types, key) for HASH_CONFIG
        self.coal = [Coal() for _ in range(2 * self.pairs)]
        self.tcp = {}
        self.tcp_done = []
        self.peer = LinkPeer(self)
        # The link behind the device (the link peer, the TCP endpoint, the
        # flow table, the steering configuration rss / hash_cfg /
        # active_pairs, cur_txq) is one machine every transmit ring feeds:
        # `link` guards it.  backlog[pair] and coal[vq] are per-ring state
        # under that ring's Virtqueue.lock.  Lock order: link, then ring
        # locks; no ring lock is held while taking link.
        self.link = threading.RLock()

    # -- configuration -----------------------------------------------------

    def config(self):
        return (self.mac + struct.pack("<HHHIBBHI", 1, self.pairs, MTU, 10000, 1,
                                       RSS_MAX_KEY, RSS_MAX_TABLE, SUPPORTED_HASH))

    def has(self, bit):
        return self.backend.has_feature(bit)

    def hdr_len(self):
        return 20 if self.has(F_HASH_REPORT) else 12

    def reset(self):
        with self.link:
            self.flows = {}
            self.rss = None
            self.hash_cfg = None
            self.active_pairs = 1 if self.device_mode else self.pairs
            for i, q in enumerate(self.backend.queues[:2 * self.pairs]):
                with q.lock:
                    if i % 2 == 0:
                        self.backlog[i // 2].clear()
                    self.coal[i] = Coal()

    # -- queues ------------------------------------------------------------

    def kick(self, q):
        i = q.index
        if self.device_mode and i == 2 * self.pairs:
            self.ctrl(q)
        elif i % 2:
            self.transmit(q, i // 2)
        else:
            self.flush(i // 2)

    def enabled(self, q, on):
        if not self.device_mode and q.index % 2 == 0:
            with self.link:
                self.active_pairs = max(1, sum(1 for k in range(self.pairs)
                                               if self.backend.queues[2 * k].enabled))
        if on:
            self.kick(q)

    def timeout(self):
        # Reads the deadlines without the ring locks: a stale value only
        # moves this wake-up, and every event wakes the timer again.
        held = [c.deadline for c in self.coal if c.old is not None]
        if not held:
            return 0.05
        return min(0.05, max(0.0, min(held) - time.monotonic()))

    # -- used buffer notifications (coalesced, §5.1.6.5.6) -------------------

    def signal(self, q, old):
        if q.index % 2 == 0:
            self.stats.signals[q.index // 2] += 1
        q.notify(old)

    def notify(self, q, old):
        """Coalesced notification of ring q (caller holds q.lock)."""
        n = (q.used_idx - old) & 0xFFFF
        if not n:
            return
        if q.index % 2 == 0:
            self.stats.completions[q.index // 2] += n
        c = self.coal[q.index]
        if c.old is None:
            if not c.coalesces():
                self.signal(q, old)
                return
            c.old = old
            c.deadline = time.monotonic() + c.usecs / 1e6
        c.held += n
        if c.packets and c.held >= c.packets:
            self.release(q.index)

    def release(self, i):
        q = self.backend.queues[i]
        with q.lock:
            c = self.coal[i]
            if c.old is not None:
                old, c.old, c.held = c.old, None, 0
                self.signal(q, old)

    def set_coal(self, i, packets, usecs):
        with self.backend.queues[i].lock:
            self.release(i)
            self.coal[i].packets = packets
            self.coal[i].usecs = usecs

    def tick(self):
        now = time.monotonic()
        for i, q in enumerate(self.backend.queues[:2 * self.pairs]):
            with q.lock:
                c = self.coal[i]
                if c.old is not None and now >= c.deadline:
                    self.release(i)
        with self.link:
            self.peer.probe(now)
            for conn in list(self.tcp.values()):
                conn.tick(now)

    # -- control queue (device front-end) ------------------------------------

    def ctrl(self, q):
        old = q.used_idx
        while (chain := q.pop()) is not None:
            data = chain.read()
            ack, result = NET_ERR, b""
            with self.link:
                if len(data) >= 2 and data[0] == CTRL_MQ:
                    ack = self.ctrl_mq(data[1], data[2:])
                elif len(data) >= 2 and data[0] == CTRL_NOTF_COAL:
                    ack, result = self.ctrl_coal(data[1], data[2:])
            n = chain.write(bytes([ack]) + result)
            q.push(chain, n)
        q.notify(old)

    def parse_rss(self, body):
        """struct virtio_net_rss_config (§5.1.6.5.7.1): le32 hash_types,
        le16 indirection_table_mask, le16 unclassified_queue, le16
        indirection_table[mask + 1], le16 max_tx_vq, u8 hash_key_length,
        key."""
        if len(body) < 8:
            return None
        types, mask, unclass = struct.unpack_from("<IHH", body, 0)
        n = mask + 1
        off = 8 + 2 * n
        if n & mask or n > RSS_MAX_TABLE or len(body) < off + 3:
            return None
        table = list(struct.unpack_from(f"<{n}H", body, 8))
        max_tx, keylen = struct.unpack_from("<HB", body, off)
        key = body[off + 3:off + 3 + keylen]
        if (len(key) != keylen or keylen > RSS_MAX_KEY or types & ~SUPPORTED_HASH
                or unclass >= self.pairs or any(t >= self.pairs for t in table)
                or not 1 <= max_tx <= self.pairs):
            return None
        return types, table, unclass, key

    @staticmethod
    def parse_hash(body):
        """struct virtio_net_hash_config (§5.1.6.5.6.4): le32 hash_types,
        le16 reserved[4], u8 hash_key_length, key."""
        if len(body) < 13:
            return None
        types, = struct.unpack_from("<I", body, 0)
        keylen = body[12]
        key = body[13:13 + keylen]
        if len(key) != keylen or keylen > RSS_MAX_KEY or types & ~SUPPORTED_HASH:
            return None
        return types, key

    def ctrl_mq(self, cmd, body):
        if cmd == MQ_VQ_PAIRS_SET and len(body) == 2:
            n, = struct.unpack("<H", body)
            if not 1 <= n <= self.pairs or not self.has(F_MQ):
                return NET_ERR
            self.active_pairs = n
            self.rss = None
            return NET_OK
        if cmd == MQ_RSS_CONFIG and self.has(F_RSS):
            cfg = self.parse_rss(body)
            if cfg is None:
                return NET_ERR
            types, table, unclass, key = cfg
            if key != MS_KEY:
                self.stats.errors.append("rss: key is not the specification's default key")
            self.rss = cfg
            self.active_pairs = max(table + [unclass]) + 1
            self.stats.rss_ok = True
            print(f"net_backend: rss config types {types:#x} table {len(table)} "
                  f"queues {sorted(set(table))} key {len(key)}", flush=True)
            return NET_OK
        if cmd == MQ_HASH_CONFIG and self.has(F_HASH_REPORT) and not self.has(F_RSS):
            cfg = self.parse_hash(body)
            if cfg is None:
                return NET_ERR
            self.hash_cfg = cfg
            return NET_OK
        return NET_ERR

    def data_vq(self, vq):
        """Whether virtqueue `vq` is an enabled receive or transmit queue
        of an active pair."""
        return vq < 2 * self.active_pairs and self.backend.queues[vq].enabled

    def ctrl_coal(self, cmd, body):
        """VIRTIO_NET_CTRL_NOTF_COAL (virtio 1.3 §5.1.6.5.6) -> (ack,
        command-specific result)."""
        if cmd in (COAL_TX_SET, COAL_RX_SET) and len(body) == 8 and self.has(F_NOTF_COAL):
            packets, usecs = struct.unpack("<II", body)
            for i in range(cmd == COAL_TX_SET, 2 * self.pairs, 2):
                self.set_coal(i, packets, usecs)
            name = "tx_set" if cmd == COAL_TX_SET else "rx_set"
            print(f"net_backend: notf_coal {name} usecs {usecs} packets {packets}", flush=True)
            return NET_OK, b""
        if cmd == COAL_VQ_SET and len(body) == 12 and self.has(F_VQ_NOTF_COAL):
            vq, _, packets, usecs = struct.unpack("<HHII", body)
            if not self.data_vq(vq):
                return NET_ERR, b""
            self.set_coal(vq, packets, usecs)
            print(f"net_backend: notf_coal vq_set vq {vq} usecs {usecs} packets {packets}", flush=True)
            return NET_OK, b""
        if cmd == COAL_VQ_GET and len(body) == 4 and self.has(F_VQ_NOTF_COAL):
            vq, = struct.unpack_from("<H", body)
            if not self.data_vq(vq):
                return NET_ERR, b""
            with self.backend.queues[vq].lock:
                c = self.coal[vq]
            print(f"net_backend: notf_coal vq_get vq {vq} usecs {c.usecs} packets {c.packets}", flush=True)
            return NET_OK, struct.pack("<II", c.packets, c.usecs)
        return NET_ERR, b""

    # -- transmit ----------------------------------------------------------

    def transmit(self, q, pair):
        """The ring's own work (copy-out, checksum completion and
        verification, segmentation, parsing) runs on the pair's worker
        without the link lock; only handing the frames to the link holds
        it."""
        with q.lock:
            old = q.used_idx
            frames = []
            while (chain := q.pop()) is not None:
                data = chain.read()
                q.push(chain, 0)
                frames.append(data)
            self.notify(q, old)
        hl = self.hdr_len()
        out = []
        for data in frames:
            self.stats.tx[pair] += 1
            if len(data) < hl + 14:
                self.stats.errors.append(f"tx: short chain {len(data)}")
                continue
            for frame in self.tx_frame(pair, data[:hl], bytearray(data[hl:])):
                p = Frame(frame)
                flow = None if p.l3 is None else (p.proto, bytes(p.src), p.sport, bytes(p.dst), p.dport)
                out.append((bytes(frame), flow))
        with self.link:
            for frame, flow in out:
                self.cur_txq = pair
                if flow is not None:
                    self.flows[flow] = pair
                self.peer.handle(frame)
            for conn in list(self.tcp.values()):
                conn.flush_ack()

    def tx_frame(self, pair, hdr, frame):
        flags, gso, hdr_len, gso_size, cstart, coff = struct.unpack_from("<BBHHHH", hdr, 0)
        if flags & HDR_F_NEEDS_CSUM:
            if not self.has(F_CSUM) or cstart + coff + 2 > len(frame):
                self.stats.csum_err[pair] += 1
                self.stats.errors.append("tx: NEEDS_CSUM without CSUM or out of range")
                return []
            s = fold(ones_sum(frame[cstart:]))
            struct.pack_into("!H", frame, cstart + coff, (~s) & 0xFFFF)
            self.stats.csum[pair] += 1
            p = Frame(frame)
            if p.l4 != cstart:
                self.stats.csum_err[pair] += 1
                self.stats.errors.append(f"tx: csum_start {cstart} is not the L4 header")
                return []
            # Verify from scratch: TCP, UDP and ICMPv6 sum a pseudo header
            # (RFC 9293 §3.1, RFC 768, RFC 8200 §8.1), ICMPv4 does not.
            length = p.l4_len()
            if p.proto in (6, 17) or (p.v6 and p.proto == 58):
                seed = p.pseudo(length)
            elif p.proto == 1 and not p.v6:
                seed = 0
            else:
                seed = None   # no checksum rule known for the protocol
            if seed is not None and fold(ones_sum(frame[p.l4:p.l4 + length], seed)) != 0xFFFF:
                self.stats.csum_err[pair] += 1
                self.stats.errors.append("tx: completed checksum does not verify (bad pseudo-header seed)")
                return []
        gtype = gso & 0x7F
        if gtype == GSO_NONE:
            return [frame]
        need = F_HOST_TSO4 if gtype == GSO_TCPV4 else F_HOST_TSO6 if gtype == GSO_TCPV6 else None
        if need is None or not self.has(need) or not flags & HDR_F_NEEDS_CSUM or not gso_size:
            self.stats.tso_err[pair] += 1
            self.stats.errors.append(f"tx: GSO type {gso} not allowed (flags {flags}, size {gso_size})")
            return []
        return self.segment(pair, frame, gso_size, hdr_len, gtype)

    def segment(self, pair, frame, mss, hdr_len, gtype):
        p = Frame(frame)
        if p.proto != 6 or p.v6 != (gtype == GSO_TCPV6):
            self.stats.tso_err[pair] += 1
            self.stats.errors.append("tso: gso_type does not match the packet")
            return []
        thl = (frame[p.l4 + 12] >> 4) * 4
        hl = p.l4 + thl
        if hdr_len and hdr_len < hl:
            self.stats.tso_err[pair] += 1
            self.stats.errors.append(f"tso: hdr_len {hdr_len} below headers {hl}")
            return []
        payload = frame[hl:p.l4 + p.l4_len()]
        seq, = struct.unpack_from("!I", frame, p.l4 + 4)
        tflags = frame[p.l4 + 13]
        ip_id = 0 if p.v6 else struct.unpack_from("!H", frame, 18)[0]
        out = []
        n = (len(payload) + mss - 1) // mss
        self.stats.tso[pair] += 1
        for i in range(n):
            chunk = payload[i * mss:(i + 1) * mss]
            seg = bytearray(frame[:hl]) + chunk
            last = i == n - 1
            f = tflags & ~(0x01 | 0x08 | 0x80)
            if last:
                f |= tflags & (0x01 | 0x08)
            if i == 0:
                f |= tflags & 0x80
            seg[p.l4 + 13] = f
            struct.pack_into("!I", seg, p.l4 + 4, (seq + i * mss) & 0xFFFFFFFF)
            if p.v6:
                struct.pack_into("!H", seg, 18, len(seg) - 54)
            else:
                struct.pack_into("!HHH", seg, 16, len(seg) - 14, (ip_id + i) & 0xFFFF, 0)
                struct.pack_into("!H", seg, 24, (~fold(ones_sum(seg[14:p.l4]))) & 0xFFFF)
            struct.pack_into("!H", seg, p.l4 + 16, 0)
            sp = Frame(seg)
            ln = len(seg) - p.l4
            struct.pack_into("!H", seg, p.l4 + 16, (~fold(ones_sum(seg[p.l4:], sp.pseudo(ln)))) & 0xFFFF)
            if fold(ones_sum(seg[p.l4:], sp.pseudo(ln))) != 0xFFFF:
                self.stats.tso_err[pair] += 1
            out.append(seg)
        self.stats.tso_segments[pair] += n
        return out

    # -- receive -----------------------------------------------------------

    def steer(self, p):
        """(pair, hash value, hash report) for a frame to the guest."""
        cfg = self.rss or self.hash_cfg
        hval, report = 0, 0
        if cfg is not None and p.l3 is not None:
            types, key = cfg[0], cfg[-1]
            if not p.v6:
                if p.proto == 6 and types & HASH_TCPV4 and p.l4 is not None and not p.fragment:
                    hval, report = toeplitz(key, p.src + p.dst + struct.pack("!HH", p.sport, p.dport)), REPORT_TCPV4
                elif p.proto == 17 and types & HASH_UDPV4 and p.l4 is not None and not p.fragment:
                    hval, report = toeplitz(key, p.src + p.dst + struct.pack("!HH", p.sport, p.dport)), REPORT_UDPV4
                elif types & HASH_IPV4:
                    hval, report = toeplitz(key, p.src + p.dst), REPORT_IPV4
            else:
                if p.proto == 6 and types & HASH_TCPV6 and p.l4 is not None and not p.fragment:
                    hval, report = toeplitz(key, p.src + p.dst + struct.pack("!HH", p.sport, p.dport)), REPORT_TCPV6
                elif p.proto == 17 and types & HASH_UDPV6 and p.l4 is not None and not p.fragment:
                    hval, report = toeplitz(key, p.src + p.dst + struct.pack("!HH", p.sport, p.dport)), REPORT_UDPV6
                elif types & HASH_IPV6:
                    hval, report = toeplitz(key, p.src + p.dst), REPORT_IPV6
        if self.rss is not None:
            types, table, unclass, key = self.rss
            pair = table[hval & (len(table) - 1)] if report else unclass
            return pair, hval, report
        pair = 0
        if p.l3 is not None:
            pair = self.flows.get((p.proto, bytes(p.dst), p.dport, bytes(p.src), p.sport), 0)
        if pair >= self.active_pairs or not self.backend.queues[2 * pair].enabled:
            pair = 0
        return pair, hval, report

    def deliver_plain(self, frame):
        self.deliver(frame, 0, GSO_NONE, 0, 0, 0, 0)

    def deliver(self, frame, flags, gso, gso_size, hdr_len, cstart, coff):
        p = Frame(frame)
        pair, hval, report = self.steer(p)
        hdr = struct.pack("<BBHHHHH", flags, gso, hdr_len, gso_size, cstart, coff, 1)
        if self.has(F_HASH_REPORT):
            hdr += struct.pack("<IHH", hval, report, 0)
            if report:
                self.stats.hash_reports += 1
        if gso:
            self.stats.rx_gso += 1
        with self.backend.queues[2 * pair].lock:
            bl = self.backlog[pair]
            if len(bl) >= BACKLOG:
                self.stats.rx_drop[pair] += 1
                return
            bl.append(hdr + frame)
            self.flush(pair)

    def flush(self, pair):
        """Moves the pair's backlog into its receive ring (the ring's worker
        on a kick, any link holder on delivery), under the ring's lock."""
        q = self.backend.queues[2 * pair]
        with q.lock:
            self.flush_locked(q, pair)

    def flush_locked(self, q, pair):
        bl = self.backlog[pair]
        if not q.active or not bl:
            return
        old = q.used_idx
        mrg = self.has(F_MRG_RXBUF)
        while bl:
            data = bl[0]
            if mrg:
                chains = []
                got = 0
                while got < len(data):
                    c = q.pop()
                    if c is None:
                        break
                    chains.append(c)
                    got += c.write_len
                if got < len(data):
                    q.last_avail = (q.last_avail - len(chains)) & 0xFFFF
                    break
                data = bytearray(data)
                struct.pack_into("<H", data, 10, len(chains))
                items = []
                off = 0
                for c in chains:
                    n = c.write(data[off:])
                    items.append((c, n))
                    off += n
                q.push_many(items)
                if len(chains) > 1:
                    self.stats.rx_merged[pair] += 1
            else:
                c = q.pop()
                if c is None:
                    break
                if c.write_len < len(data):
                    q.last_avail = (q.last_avail - 1) & 0xFFFF
                    self.stats.rx_drop[pair] += 1
                    self.stats.errors.append(f"rx: {len(data)}-byte frame exceeds a {c.write_len}-byte buffer")
                    bl.popleft()
                    continue
                q.push(c, c.write(data))
            bl.popleft()
            self.stats.rx[pair] += 1
        self.notify(q, old)

    # -- link peer extensions ----------------------------------------------

    def reflect(self, src_mac, header, payload):
        if len(payload) < 20 or payload[:4] != b"R0MQ":
            return
        body = bytearray(payload)
        struct.pack_into("!H", body, 14, self.cur_txq)
        self.stats.reflect[self.cur_txq] += 1
        src = bytes(body[16:20]) if body[16:20] != b"\x00" * 4 else bytes(header[16:20])
        dst = bytes(header[12:16])
        self.deliver_plain(eth(src_mac, GW_MAC, ETH_IP4, ipv4(src, dst, MQ_PROTO, body), pad=False))

    def burst(self, src_mac, header, payload):
        count, = struct.unpack_from("!I", payload, 4)
        count = min(count, 128)
        body = bytearray(payload)
        src, dst = bytes(header[16:20]), bytes(header[12:16])
        for seq in range(count):
            struct.pack_into("!I", body, 8, seq)
            self.deliver_plain(eth(src_mac, GW_MAC, ETH_IP4, ipv4(src, dst, BURST_PROTO, body), pad=False))
        self.stats.bursts += 1
        print(f"net_backend: coal burst {count} frames", flush=True)

    def max_tcp_payload(self, mss):
        """Payload per frame to the guest: a GSO frame of whole segments up
        to the 65535-byte IPv4 total length with GUEST_TSO4, else one MSS."""
        if self.has(F_GUEST_TSO4):
            return (65535 - 40) // mss * mss
        return mss

    def send_tcp(self, mac, gip, th, data, mss):
        seg = bytearray(th) + data
        ph = pseudo(GW_IP, gip, 6, len(seg))
        frame_head = eth(mac, GW_MAC, ETH_IP4, ipv4(GW_IP, gip, 6, seg, frag=0x4000)[:20], pad=False)
        if len(data) > mss and self.has(F_GUEST_TSO4):
            struct.pack_into("!H", seg, 16, fold(ph))
            self.deliver(frame_head + bytes(seg), HDR_F_NEEDS_CSUM, GSO_TCPV4, mss,
                         34 + len(th), 34, 16)
            return
        struct.pack_into("!H", seg, 16, (~fold(ones_sum(seg, ph))) & 0xFFFF)
        flags = HDR_F_DATA_VALID if self.has(F_GUEST_CSUM) else 0
        self.deliver(frame_head + bytes(seg), flags, GSO_NONE, 0, 0, 0, 0)

    def tcp_input(self, src_mac, header, payload):
        if len(payload) < 20 or bytes(header[16:20]) != GW_IP:
            return
        sport, dport, seq, ack, off, flags, win = struct.unpack_from("!HHIIBBH", payload, 0)
        hl = (off >> 4) * 4
        length = struct.unpack_from("!H", header, 2)[0] - len(header)
        src = bytes(header[12:16])
        if fold(ones_sum(payload[:length], pseudo(src, GW_IP, 6, length))) != 0xFFFF:
            self.stats.errors.append("tcp: segment with a bad checksum")
            return
        key = (src, sport)
        seg = {"seq": seq, "ack": ack, "flags": flags, "win": win, "data": bytes(payload[hl:length])}
        conn = self.tcp.get(key)
        if conn is None:
            if dport != TCP_PORT or flags & 0x17 != 0x02:
                if not flags & 0x04:
                    self.rst(src_mac, src, sport, dport, seq, ack, flags, len(seg["data"]))
                return
            mss, ws = None, None
            i = 20
            while i < hl:
                kind = payload[i]
                if kind == 0:
                    break
                if kind == 1:
                    i += 1
                    continue
                ln = payload[i + 1]
                if kind == 2 and ln == 4:
                    mss, = struct.unpack_from("!H", payload, i + 2)
                elif kind == 3 and ln == 3:
                    ws = min(payload[i + 2], 14)
                i += max(ln, 2)
            seg.update(mss=mss, wscale=ws)
            self.tcp[key] = TcpEndpoint(self, bytes(src_mac), src, sport, seg)
            print(f"net_backend: tcp connection from port {sport} mss {mss} wscale {ws}", flush=True)
            return
        if flags & 0x02:
            return
        conn.input(seg)

    def rst(self, mac, gip, sport, dport, seq, ack, flags, dlen):
        if flags & 0x10:
            th = struct.pack("!HHIIBBHHH", dport, sport, ack, 0, 5 << 4, 0x04, 0, 0, 0)
        else:
            th = struct.pack("!HHIIBBHHH", dport, sport, 0, (seq + dlen + (1 if flags & 3 else 0)) & 0xFFFFFFFF,
                             5 << 4, 0x14, 0, 0, 0)
        self.send_tcp(mac, gip, th, b"", 1460)

    def tcp_closed(self, conn, error):
        self.tcp.pop((conn.gip, conn.gport), None)
        if error:
            self.stats.errors.append(f"tcp: {error}")
        self.tcp_done.append(conn)
        dt = time.monotonic() - conn.t0
        print(f"net_backend: tcp rx {conn.rcv} bytes (bad {conn.rx_bad}), tx {conn.una} bytes acked, "
              f"retransmits {conn.retransmits}, {dt:.2f} s ({(conn.rcv + conn.una) / dt / 1e6:.2f} MB/s)",
              flush=True)

    # -- summary -----------------------------------------------------------

    def summary(self):
        s = self.stats
        a = self.backend.acked
        print(f"net_backend: negotiated features {a:#x}", flush=True)
        print(f"net_backend: tx frames per queue {s.tx} reflected per queue {s.reflect}", flush=True)
        print(f"net_backend: rx frames per queue {s.rx} gso {s.rx_gso} merged {sum(s.rx_merged)} "
              f"dropped {sum(s.rx_drop)} hash reports {s.hash_reports}", flush=True)
        print(f"net_backend: csum offload frames {sum(s.csum)} errors {sum(s.csum_err)}", flush=True)
        print(f"net_backend: tso frames {sum(s.tso)} segments {sum(s.tso_segments)} "
              f"errors {sum(s.tso_err)}", flush=True)
        print(f"net_backend: rx signals per queue {s.signals} completions {s.completions}", flush=True)
        for e in s.errors[:20]:
            print(f"net_backend: error: {e}", flush=True)
        fails = []
        if s.errors:
            fails.append(f"{len(s.errors)} errors")
        if not all(s.reflect):
            fails.append("a transmit queue carried no reflector traffic")
        if not sum(s.csum) or sum(s.csum_err):
            fails.append("no clean checksum offload")
        if sum(s.tso_err) or (self.args.expect_tso and not sum(s.tso)):
            fails.append("TSO")
        done = [c for c in self.tcp_done if c.rcv == BULK and c.una == BULK and not c.rx_bad]
        if not done:
            fails.append("TCP exchange incomplete")
        if a >> F_GUEST_TSO4 & 1 and not s.rx_gso:
            fails.append("no GSO frame delivered")
        if self.device_mode and not s.rss_ok:
            fails.append("no RSS configuration")
        if self.device_mode and a >> F_HASH_REPORT & 1 and not s.hash_reports:
            fails.append("no hash reported")
        print("net_backend: ok" if not fails else f"net_backend: FAILED: {'; '.join(fails)}", flush=True)
        return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("socket")
    ap.add_argument("--frontend", choices=("netdev", "device"), default="netdev")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--no-mrg", action="store_true")
    ap.add_argument("--expect-tso", action="store_true")
    args = ap.parse_args()
    self_test()
    dev = NetDevice(args)
    vu.serve(dev, args.socket)
    sys.exit(0 if dev.summary() else 1)


if __name__ == "__main__":
    main()
