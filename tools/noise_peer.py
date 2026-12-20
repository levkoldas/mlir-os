"""Noise IK reference and the host end of the guest's private message
transport (guest/net/msg.mlir).

Noise (rev 34) Noise_IK_25519_ChaChaPoly_SHA256 written from the
specification: CipherState (§5.1), SymmetricState (§5.2), HandshakeState
(§5.3), pattern IK (§7.5), explicit transport nonces (§11.4).  X25519 and
ChaCha20-Poly1305 come from `cryptography`, SHA-256 and HMAC from the
standard library.  On top of it the reliable message protocol of msg.mlir:
fragments with byte offsets, SACK ACKs carrying receiver grants
(Homa-style unscheduled prefix of 16 KiB, then grants), retransmission
(SACK DupThresh 3 and a retransmission timeout with backoff; a sender that
waits for a grant with nothing in flight probes with its last fragment) and
duplicate suppression by message ID.

  noise_peer.py vectors
      check the reference against the cacophony vector for
      Noise_IK_25519_ChaChaPoly_SHA256 (embedded below, from
      https://github.com/haskell-cryptography/cacophony vectors/cacophony.txt).
  noise_peer.py peer LOG HOST PORT [--seconds S] [--loss P] [--seed N]
                [--profile basic|loss]
      wait for the guest's "msg: static key <hex>" line in LOG, perform the
      IK handshake as initiator with HOST_STATIC_PRIV towards HOST:PORT,
      send the profile's messages and check their echoes (basic: 100
      messages of 1 byte to 64 KiB, then a replayed and a tampered packet
      that must get no echo; loss: 1-byte to 300 KiB messages), then send
      "R0-MSG-END".  --loss drops that fraction of the datagrams in both
      directions (handshake included) from a random.Random(--seed) stream,
      so a run is reproducible.  Prints "noise_peer: ok" and exits 0, or
      exits 1 when the key did not appear within S seconds (default 240)
      or the exchange did not finish within S seconds after it.

Wire format (msg.mlir): byte 0 type, bytes 1-4 a session index (LE32).
  1 init      sender index, Noise message 1 (e, enc s, enc payload) where
              the payload is the 12-byte TAI64N timestamp; prologue
              "ring0-msg/1" || header (5 bytes)
  2 response  receiver index, Noise message 2 (e, enc payload) where the
              payload is the responder's sender index (LE32)
  3 transport receiver index, LE64 counter, frame, ChaCha20-Poly1305 of
              the payload with nonce 0^4 || LE64(counter) and the frame as
              associated data.  Frames (little-endian):
              DATA [1][flags][inc u32][seq u64][low u64][len u32][off u32]
              ACK  [2][n][inc u32][seq u64][grant u32] n x [lo u32][hi u32]
"""
import argparse
import hashlib
import hmac
import os
import random
import re
import socket
import struct
import sys
import time

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives import serialization

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready

PROTOCOL = b"Noise_IK_25519_ChaChaPoly_SHA256"
MAX_NONCE = 2**64 - 1
LABEL = b"ring0-msg/1"
# Static key of the host peer; guest/test/net/msg_test.mlir provisions the
# matching public key.
HOST_STATIC_PRIV = bytes.fromhex("e61ef9919cde45dd5f82166404bd08e38bceb5dfdfded0a34c8df7ed542214d1")

IK_VECTOR = {
    "init_prologue": "4a6f686e2047616c74",
    "init_static": "e61ef9919cde45dd5f82166404bd08e38bceb5dfdfded0a34c8df7ed542214d1",
    "init_ephemeral": "893e28b9dc6ca8d611ab664754b8ceb7bac5117349a4439a6b0569da977c464a",
    "init_remote_static": "31e0303fd6418d2f8c0e78b91f22e8caed0fbe48656dcf4767e4834f701b8f62",
    "resp_static": "4a3acbfdb163dec651dfa3194dece676d437029c62a408b4c5ea9114246e4893",
    "resp_ephemeral": "bbdb4cdbd309f1a1f2e1456967fe288cadd6f712d65dc7b7793d5e63da6b375b",
    "handshake_hash": "0b0f68fb0c27e03ce9b97565995ed4838cc0581b762ef72b062f6a546419fad7",
    "messages": [
        ("4c756477696720766f6e204d69736573",
         "ca35def5ae56cec33dc2036731ab14896bc4c75dbb07a61f879f8e3afa4c7944718da798efbcd91528520204f904b9bd6c7413dccdc214d951e15253e39987f18146e8cd0873654207148333479d4d16c289f0294b29960a72f48e0b7bba2e89083169825e59642148d492020664ccf7"),
        ("4d757272617920526f746862617264",
         "95ebc60d2b1fa672c1f46a8aa265ef51bfe38e7ccb39ec5be34069f1448088435361e70b2ed446e6c9ec387d1d6b3b840f194e373979d241b203c4acafccf5"),
        ("462e20412e20486179656b", "050e9f3c8fac16b68dbce8f8c4bfbf6617c897f9ada4aa29aa19c8"),
        ("4361726c204d656e676572", "344233a6cabb7141d80f3da2fedc311d9646bbb0f505afe403a667"),
        ("4a65616e2d426170746973746520536179", "62cdeeb172ad7ade7aa7d9e069da5790f12331bfa00177787a1d0810c67dc3b2b4"),
        ("457567656e2042f6686d20766f6e2042617765726b", "029bead1b40992327044d409d9a1f3ad8f36c3c452775d557e18bbeb2e8dfcead32d514024"),
    ],
}


def x25519_pub(priv):
    return X25519PrivateKey.from_private_bytes(priv).public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def dh(priv, pub):
    return X25519PrivateKey.from_private_bytes(priv).exchange(X25519PublicKey.from_public_bytes(pub))


def hkdf2(ck, ikm):
    """HKDF(chaining_key, input_key_material, 2) (§4.3)."""
    temp = hmac.new(ck, ikm, hashlib.sha256).digest()
    o1 = hmac.new(temp, b"\x01", hashlib.sha256).digest()
    o2 = hmac.new(temp, o1 + b"\x02", hashlib.sha256).digest()
    return o1, o2


def nonce_bytes(n):
    return b"\x00" * 4 + struct.pack("<Q", n)


class CipherState:
    """§5.1, with SetNonce for explicit transport nonces (§11.4)."""

    def __init__(self, k=None):
        self.k, self.n = k, 0

    def encrypt(self, ad, pt):
        if self.k is None:
            return pt
        if self.n == MAX_NONCE:
            raise ValueError("nonce exhausted")
        ct = ChaCha20Poly1305(self.k).encrypt(nonce_bytes(self.n), pt, ad)
        self.n += 1
        return ct

    def decrypt(self, ad, ct):
        if self.k is None:
            return ct
        if self.n == MAX_NONCE:
            raise ValueError("nonce exhausted")
        pt = ChaCha20Poly1305(self.k).decrypt(nonce_bytes(self.n), ct, ad)
        self.n += 1
        return pt


class HandshakeIK:
    """HandshakeState (§5.3) for IK (§7.5): <- s ... -> e, es, s, ss  <- e, ee, se."""

    def __init__(self, initiator, prologue, s, rs=None, e=None):
        self.initiator = initiator
        self.h = PROTOCOL  # exactly HASHLEN bytes: used as is (§5.2)
        self.ck = self.h
        self.cs = CipherState()
        self.s, self.spub = s, x25519_pub(s)
        self.e = e
        self.rs, self.re = rs, None
        self.mix_hash(prologue)
        self.mix_hash(rs if initiator else self.spub)

    def mix_hash(self, data):
        self.h = hashlib.sha256(self.h + data).digest()

    def mix_key(self, ikm):
        self.ck, k = hkdf2(self.ck, ikm)
        self.cs = CipherState(k)

    def enc_hash(self, pt):
        ct = self.cs.encrypt(self.h, pt)
        self.mix_hash(ct)
        return ct

    def dec_hash(self, ct):
        pt = self.cs.decrypt(self.h, ct)
        self.mix_hash(ct)
        return pt

    def _ephemeral(self):
        if self.e is None:
            self.e = os.urandom(32)
        epub = x25519_pub(self.e)
        self.mix_hash(epub)
        return epub

    def write1(self, payload):
        epub = self._ephemeral()
        self.mix_key(dh(self.e, self.rs))
        cs = self.enc_hash(self.spub)
        self.mix_key(dh(self.s, self.rs))
        return epub + cs + self.enc_hash(payload)

    def read1(self, msg):
        self.re = msg[:32]
        self.mix_hash(self.re)
        self.mix_key(dh(self.s, self.re))
        self.rs = self.dec_hash(msg[32:80])
        self.mix_key(dh(self.s, self.rs))
        return self.dec_hash(msg[80:])

    def write2(self, payload):
        epub = self._ephemeral()
        self.mix_key(dh(self.e, self.re))
        self.mix_key(dh(self.e, self.rs))
        return epub + self.enc_hash(payload)

    def read2(self, msg):
        self.re = msg[:32]
        self.mix_hash(self.re)
        self.mix_key(dh(self.e, self.re))
        self.mix_key(dh(self.s, self.re))
        return self.dec_hash(msg[32:])

    def split(self):
        """(initiator -> responder, responder -> initiator) (§5.2 Split)."""
        k1, k2 = hkdf2(self.ck, b"")
        return CipherState(k1), CipherState(k2)


def check_vectors():
    v = IK_VECTOR
    pro = bytes.fromhex(v["init_prologue"])
    ini = HandshakeIK(True, pro, bytes.fromhex(v["init_static"]),
                      bytes.fromhex(v["init_remote_static"]), bytes.fromhex(v["init_ephemeral"]))
    rsp = HandshakeIK(False, pro, bytes.fromhex(v["resp_static"]), None, bytes.fromhex(v["resp_ephemeral"]))
    msgs = [(bytes.fromhex(p), bytes.fromhex(c)) for p, c in v["messages"]]
    m = ini.write1(msgs[0][0])
    assert m == msgs[0][1], "message 1"
    assert rsp.read1(m) == msgs[0][0]
    m = rsp.write2(msgs[1][0])
    assert m == msgs[1][1], "message 2"
    assert ini.read2(m) == msgs[1][0]
    assert ini.h == rsp.h == bytes.fromhex(v["handshake_hash"]), "handshake hash"
    i_send, i_recv = ini.split()
    r_recv, r_send = rsp.split()
    for k, (p, c) in enumerate(msgs[2:]):
        src, dst = (i_send, r_recv) if k % 2 == 0 else (r_send, i_recv)
        assert src.encrypt(b"", p) == c, "transport message %d" % (k + 3)
        assert dst.decrypt(b"", c) == p
    print("noise_peer: cacophony Noise_IK_25519_ChaChaPoly_SHA256 vector ok")


def tai64n(ns):
    return struct.pack(">QI", 0x400000000000000A + ns // 10**9, ns % 10**9)


UNSCHED = 16384
GRANT_STEP = 65536
SACK_MAX = 16
DATA_HDR = struct.Struct("<BBIQQII")
ACK_HDR = struct.Struct("<BBIQI")
SACK = struct.Struct("<II")
WIRE_HDR = struct.Struct("<BIQ")
FRAG = 1500 - 20 - 8 - WIRE_HDR.size - DATA_HDR.size - 16


class OutMsg:
    """A message being sent: per-fragment send time (None = to send),
    transmission count and acknowledgement."""

    def __init__(self, seq, data):
        self.seq, self.data = seq, data
        self.n = max(1, -(-len(data) // FRAG))
        self.sent = [None] * self.n
        self.ntx = [0] * self.n
        self.acked = [False] * self.n
        self.grant = min(len(data), UNSCHED)
        self.next = 0
        self.last = time.monotonic()
        self.backoff = 0

    def done(self):
        return all(self.acked)


class InMsg:
    def __init__(self, length):
        self.buf = bytearray(length)
        self.ranges = []  # disjoint sorted [lo, hi)

    def add(self, lo, hi):
        rs = self.ranges + [[lo, hi]]
        rs.sort()
        out = []
        for a, b in rs:
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        self.ranges = out

    def covers(self, lo, hi):
        return any(a <= lo and hi <= b for a, b in self.ranges)

    def rcvd(self):
        return sum(b - a for a, b in self.ranges)


class Peer:
    def __init__(self, sock, addr, guest_pub, loss=0.0, seed=1):
        self.sock, self.addr, self.guest_pub = sock, addr, guest_pub
        self.send = self.recv = None
        self.remote_index = None
        self.counter = 0
        self.loss, self.rng = loss, random.Random(seed)
        self.inc = random.Random(seed ^ 0x5EED).randrange(1, 2**32)
        self.next_seq = 0
        self.out = {}            # seq -> OutMsg
        self.inc_peer = None     # guest incarnation
        self.partial = {}        # seq -> InMsg
        self.delivered = set()   # completed guest message IDs
        self.inbox = []
        self.rto = 0.2
        self.last_pkt = None
        self.stats = {"sent": 0, "retx": 0, "rto": 0, "dropped": 0, "acks": 0}

    # Lossy datagram I/O.
    def tx(self, pkt):
        if self.loss and self.rng.random() < self.loss:
            self.stats["dropped"] += 1
            return
        self.sock.sendto(pkt, self.addr)

    def rx(self, timeout):
        self.sock.settimeout(max(0.001, timeout))
        try:
            pkt, _ = self.sock.recvfrom(4096)
        except TimeoutError:
            return None
        if self.loss and self.rng.random() < self.loss:
            self.stats["dropped"] += 1
            return b""
        return pkt

    def handshake(self, deadline):
        backoff = 0.25
        while time.monotonic() < deadline:
            sidx = struct.unpack("<I", os.urandom(4))[0]
            hdr = b"\x01" + struct.pack("<I", sidx)
            hs = HandshakeIK(True, LABEL + hdr, HOST_STATIC_PRIV, self.guest_pub)
            self.tx(hdr + hs.write1(tai64n(time.time_ns())))
            until = min(deadline, time.monotonic() + backoff)
            while time.monotonic() < until:
                pkt = self.rx(until - time.monotonic())
                if pkt is None:
                    break
                if len(pkt) != 57 or pkt[0] != 2 or struct.unpack("<I", pkt[1:5])[0] != sidx:
                    continue
                payload = hs.read2(pkt[5:])
                self.remote_index = struct.unpack("<I", payload)[0]
                self.send, self.recv = hs.split()
                self.local_index = sidx
                print(f"noise_peer: handshake ok, hash {hs.h.hex()}", flush=True)
                return
            backoff = min(backoff * 2, 4.0)
        raise SystemExit("noise_peer: handshake timed out")

    def packet(self, frame, payload=b""):
        n = self.counter
        self.counter += 1
        ct = ChaCha20Poly1305(self.send.k).encrypt(nonce_bytes(n), payload, frame)
        return WIRE_HDR.pack(3, self.remote_index, n) + frame + ct

    # Sender.
    def low(self):
        return min(self.out) if self.out else self.next_seq

    def frag(self, m, i, retx):
        off = i * FRAG
        body = m.data[off:off + FRAG]
        frame = DATA_HDR.pack(1, 0, self.inc, m.seq, self.low(), len(m.data), off)
        m.sent[i] = time.monotonic()
        m.ntx[i] += 1
        self.stats["sent"] += 1
        if retx:
            self.stats["retx"] += 1
        self.last_pkt = self.packet(frame, body)
        self.tx(self.last_pkt)

    def service(self, m):
        now = time.monotonic()
        # Retransmission timeout: everything unacknowledged again, or a probe
        # for a lost grant.
        if now - m.last > self.rto * (2 ** m.backoff):
            pending = [i for i in range(m.next) if not m.acked[i]]
            if pending or m.next < m.n:
                self.stats["rto"] += 1
                m.backoff = min(m.backoff + 1, 4)
                m.last = now
                for i in pending:
                    m.sent[i] = None
                if not pending and m.next > 0:
                    self.frag(m, m.next - 1, True)
        for i in range(m.next):
            if m.sent[i] is None and not m.acked[i]:
                self.frag(m, i, True)
        while m.next < m.n and (m.next == 0 or m.next * FRAG < m.grant):
            self.frag(m, m.next, False)
            m.next += 1

    def on_ack(self, frame, ranges):
        _, n, inc, seq, grant = ACK_HDR.unpack(frame)
        self.stats["acks"] += 1
        m = self.out.get(seq)
        if inc != self.inc or m is None:
            return
        m.grant = max(m.grant, min(grant, len(m.data)))
        progress = False
        for lo, hi in ranges:
            for i in range(m.next):
                flo, fhi = i * FRAG, min((i + 1) * FRAG, len(m.data))
                if lo <= flo and fhi <= hi and not m.acked[i]:
                    m.acked[i] = progress = True
        if progress:
            m.last, m.backoff = time.monotonic(), 0
        # SACK loss detection: three later fragments acknowledged.
        above = 0
        for i in reversed(range(m.next)):
            if m.acked[i]:
                above += 1
            elif m.sent[i] is not None and m.ntx[i] == 1 and above >= 3:
                m.sent[i] = None

    # Receiver.
    def on_data(self, frame, payload):
        _, flags, inc, seq, low, length, off = DATA_HDR.unpack(frame)
        if inc != self.inc_peer:
            self.inc_peer, self.partial, self.delivered = inc, {}, set()
        for s in [s for s in self.partial if s < low]:
            del self.partial[s]
        if seq in self.delivered or seq < low:
            self.ack(inc, seq, length, [[0, length]])
            return
        m = self.partial.setdefault(seq, InMsg(length))
        m.buf[off:off + len(payload)] = payload
        m.add(off, off + len(payload))
        if m.rcvd() == length:
            del self.partial[seq]
            self.delivered.add(seq)
            self.inbox.append(bytes(m.buf))
            self.ack(inc, seq, length, [[0, length]])
        else:
            grant = min(length, max(UNSCHED, m.rcvd() + GRANT_STEP))
            self.ack(inc, seq, grant, m.ranges[:SACK_MAX])

    def ack(self, inc, seq, grant, ranges):
        frame = ACK_HDR.pack(2, len(ranges), inc, seq, grant) + b"".join(SACK.pack(a, b) for a, b in ranges)
        self.tx(self.packet(frame))

    def pump(self, timeout):
        """Handles datagrams for up to timeout seconds (returns after the
        first one)."""
        pkt = self.rx(timeout)
        if pkt is not None:
            self.handle(pkt)

    def handle(self, pkt):
        if not pkt or len(pkt) < WIRE_HDR.size + 1 + 16 or pkt[0] != 3:
            return
        _, idx, n = WIRE_HDR.unpack(pkt[:WIRE_HDR.size])
        if idx != self.local_index:
            return
        body = pkt[WIRE_HDR.size:]
        if body[0] == 1 and len(body) >= DATA_HDR.size + 16:
            frame, ct = body[:DATA_HDR.size], body[DATA_HDR.size:]
        elif body[0] == 2 and len(body) >= ACK_HDR.size + 16:
            k = body[1]
            frame, ct = body[:ACK_HDR.size + SACK.size * k], body[ACK_HDR.size + SACK.size * k:]
        else:
            return
        try:
            payload = ChaCha20Poly1305(self.recv.k).decrypt(nonce_bytes(n), ct, frame)
        except Exception:
            return
        if frame[0] == 1:
            self.on_data(frame, payload)
        else:
            ranges = [SACK.unpack(frame[ACK_HDR.size + SACK.size * i:ACK_HDR.size + SACK.size * (i + 1)])
                      for i in range(frame[1])]
            self.on_ack(frame[:ACK_HDR.size], ranges)

    def linger(self, idle, deadline):
        """Keeps answering (ACKing retransmitted fragments whose final ACK
        was lost) until no datagram arrived for idle seconds."""
        last = time.monotonic()
        while time.monotonic() - last < idle and time.monotonic() < deadline:
            pkt = self.rx(0.05)
            if pkt is None:
                continue
            last = time.monotonic()
            self.handle(pkt)

    def start(self, data):
        seq = self.next_seq
        self.next_seq += 1
        self.out[seq] = OutMsg(seq, data)
        self.service(self.out[seq])
        return seq

    def send_message(self, data, deadline):
        seq = self.start(data)
        m = self.out[seq]
        while not m.done():
            if time.monotonic() >= deadline:
                raise SystemExit("noise_peer: message %d (%d bytes) not acknowledged" % (seq, len(data)))
            self.pump(0.005)
            self.service(m)
        del self.out[seq]

    def receive(self, timeout):
        """Next delivered message, or None after timeout seconds; keeps the
        outbound messages moving."""
        until = time.monotonic() + timeout
        while not self.inbox and time.monotonic() < until:
            self.pump(min(0.005, max(0.0, until - time.monotonic())))
            for m in list(self.out.values()):
                self.service(m)
        return self.inbox.pop(0) if self.inbox else None


def message(i, size):
    head = b"ring0 msg %03d " % i
    body = bytes((i * 31 + k) & 255 for k in range(size))
    return (head + body)[:size] if size >= len(head) else body


BASIC_SIZES = [1, 16, FRAG, FRAG + 1, 5000, 65536] + [1 + (i * 977) % 4000 for i in range(94)]
LOSS_SIZES = [65536, 307200, 1, 5000, FRAG + 1, 65536, 307200, 100000, 2, 65536]


def run_peer(log, host, port, seconds, loss, seed, profile):
    ready(port)
    deadline = time.monotonic() + seconds
    key = None
    while key is None:
        if time.monotonic() >= deadline:
            raise SystemExit("noise_peer: guest static key never printed")
        try:
            with open(log, "rb") as f:
                m = re.search(rb"^msg: static key ([0-9a-f]{64})\s*$", f.read(), re.M)
        except FileNotFoundError:
            m = None
        if m:
            key = bytes.fromhex(m.group(1).decode())
        else:
            time.sleep(0.2)
    print(f"noise_peer: guest static key {key.hex()}", flush=True)
    # The exchange gets its own budget: a loaded host may take long to boot
    # the guest up to its echo test.
    deadline = time.monotonic() + seconds
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    peer = Peer(sock, (host, port), key, loss, seed)
    peer.handshake(deadline)
    sizes = BASIC_SIZES if profile == "basic" else LOSS_SIZES
    kept = None
    for i, size in enumerate(sizes):
        data = message(i, size)
        peer.send_message(data, deadline)
        if i == 2:
            kept = peer.last_pkt  # a delivered single-fragment message
        got = peer.receive(max(0.0, deadline - time.monotonic()))
        if got != data:
            raise SystemExit("noise_peer: echo %d (%d bytes) %s" % (i, size, "missing" if got is None else "differs"))
    print("noise_peer: %d echoes ok (%d to %d bytes)" % (len(sizes), min(sizes), max(sizes)), flush=True)
    if profile == "basic":
        # A replayed packet and a tampered one must not be delivered (no echo).
        peer.tx(kept)
        bad = bytearray(peer.packet(DATA_HDR.pack(1, 0, peer.inc, peer.next_seq, peer.low(), 8, 0), b"tampered"))
        bad[-20] ^= 1
        peer.tx(bytes(bad))
        got = peer.receive(2.0)
        if got is not None:
            raise SystemExit("noise_peer: replayed or tampered packet was echoed")
        print("noise_peer: replay and tamper rejected", flush=True)
    peer.send_message(b"R0-MSG-END", deadline)
    # The guest's last echo may still wait for an ACK that was lost.
    peer.linger(6.0, deadline)
    print("noise_peer: sent %d fragments, retransmitted %d, %d timeouts, %d datagrams dropped" %
          (peer.stats["sent"], peer.stats["retx"], peer.stats["rto"], peer.stats["dropped"]), flush=True)
    print("noise_peer: ok", flush=True)


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "vectors":
        check_vectors()
    elif len(sys.argv) >= 5 and sys.argv[1] == "peer":
        ap = argparse.ArgumentParser(prog="noise_peer.py peer")
        ap.add_argument("log")
        ap.add_argument("host")
        ap.add_argument("port", type=int)
        ap.add_argument("--seconds", type=int, default=240)
        ap.add_argument("--loss", type=float, default=0.0)
        ap.add_argument("--seed", type=int, default=1)
        ap.add_argument("--profile", choices=("basic", "loss"), default="basic")
        a = ap.parse_args(sys.argv[2:])
        run_peer(a.log, a.host, a.port, a.seconds, a.loss, a.seed, a.profile)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    main()
